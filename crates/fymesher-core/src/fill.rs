//! FYM-H1: hole fills that are not slivers. The second and third stage of Liepa 2003 ("Filling holes in meshes",
//! SGP 2003, docs/PAPERS.md) applied to the patches a hole fill made, plus the collinear-slit zip.
//!
//! Stage 1 (minimum-weight triangulation, Liepa §3: lexicographic (worst dihedral, area) weight) already exists:
//! `clean::liepa_dp`, used by `clean.t210`'s seal. This module takes its output (the fill triangles appended after
//! the kept faces) and runs:
//! - **refinement** (Liepa §4): every boundary vertex gets the density sigma = mean length of its kept (non-fill)
//!   edges; a fill triangle (i, j, k) with centroid c and sigma_c = mean(sigma_i, sigma_j, sigma_k) is split at c when
//!   for every m in {i, j, k}: alpha |c - v_m| > sigma_c and alpha |c - v_m| > sigma_m (alpha = sqrt 2); the three
//!   edges of a split triangle are relaxed, and after each splitting round every interior fill edge is relaxed until
//!   none swaps ("relax" = Liepa's circumsphere test: swap edge (a, b) of faces (a, b, c), (b, a, d) when d lies
//!   inside the smallest sphere through a, b, c). Rounds end when no triangle splits.
//! - **fairing** (Liepa §5, uniform umbrella): the interior vertices x_I solve U^2(v) = 0 for every v in I, U the
//!   uniform umbrella operator U(v) = (1 / d_v) sum_{n in N(v)} x_n - x_v over the WHOLE one-ring (so the boundary
//!   vertices' kept neighbours enter: the patch continues the surrounding surface, tangent-continuous at the loop).
//!   Multiplying row v by d_v gives the symmetric system L D^-1 L x = 0 (L = A - D the graph Laplacian), i.e. the
//!   minimiser of sum_w d_w |U(w)|^2; solved per coordinate with Jacobi-preconditioned conjugate gradients.
//!
//! - **crease-aware fairing** (FYM-H2, `fair` only; Jun 2005 piecewise hole filling): a patch that a crease line
//!   crosses is split along the restored crease (paired ends joined by a Hermite polyline, or three ends joined at a
//!   corner) and each side is refined and faired on its own with the crease held ([`crease_plan`]).
//!
//! Collinear slit zip (Borodin, Novotni & Klein 2002, "Progressive gap closing for mesh repairing": vertex-edge
//! contraction): a loop whose vertices lie on one line (a collinear stitch triangle dropped as degenerate) cannot be
//! triangulated; the kept face across the loop's long edge is split at the chain vertices, which closes the loop
//! without moving a vertex ([`zip_slit`]).
//!
//! Every loop is bounded ([`MAX_ROUNDS`], [`MAX_RELAX_SWEEPS`], [`crate::bounds::MAX_FILL_NEW_VERTS_PER_HOLE`],
//! [`crate::bounds::MAX_FILL_NEW_VERTS`], CG iterations) and deterministic (patches in face order, faces in index
//! order, sorted neighbour lists; hash maps are lookups only).

use crate::edges::key;
use crate::math::*;
use serde::Serialize;
use std::collections::{HashMap, HashSet};

/// `minimal` (Liepa stage 1 only: the seal's DP output as it is), `refine` (+ stage 2), `fair` (+ stage 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FillMode {
    Minimal,
    Refine,
    Fair,
}

impl FillMode {
    /// Parse the `fill` param value.
    pub fn parse(s: &str) -> Option<FillMode> {
        match s {
            "minimal" => Some(FillMode::Minimal),
            "refine" => Some(FillMode::Refine),
            "fair" => Some(FillMode::Fair),
            _ => None,
        }
    }
}

/// Liepa's density factor alpha.
pub const ALPHA: f64 = std::f64::consts::SQRT_2;
/// Splitting rounds per patch.
pub const MAX_ROUNDS: usize = 64;
/// Relaxation sweeps over a patch after each splitting round.
pub const MAX_RELAX_SWEEPS: usize = 64;
/// Conjugate-gradient iterations per coordinate of the fairing solve (and the relative residual it stops at).
pub const MAX_CG_ITERS: usize = 4000;
pub const CG_TOL: f64 = 1e-10;

/// What [`refine_fair`] did (report field `seal.fill`, present only when `fill` is not `minimal`).
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct FillStats {
    pub mode: String,
    /// Edge-connected fill patches (one per sealed loop).
    pub patches: usize,
    /// Fill faces in / out (out = `fill_faces` of the mesh after this step).
    pub fill_faces_in: usize,
    pub fill_faces: usize,
    /// Interior fill vertices after the step (the seal's fan centres + the refinement's new vertices).
    pub fill_vertices: usize,
    /// Vertices the refinement added.
    pub refine_new_vertices: usize,
    pub relax_swaps: usize,
    /// Patches whose refinement stopped at the per-hole or per-mesh vertex bound.
    pub capped_patches: usize,
    /// Vertices the fairing solved for, the CG iterations it took (max over x, y, z) and its final relative residual.
    pub faired_vertices: usize,
    pub cg_iters: usize,
    pub cg_rel_residual: f64,
    /// `cholesky` (faer sparse LLT, the default) or `cg` (the fallback when the factorisation fails).
    pub solver: String,
    /// Patches whose fairing added a fold (an edge inside the patch or on its loop whose two faces are more than 120
    /// degrees apart): put back to the refined positions.
    pub fair_reverted_patches: usize,
    /// FYM-H2 (`fair` only): patches filled piecewise along restored creases, crease lines paired across a hole,
    /// corners restored (three creases meeting inside a hole) and the vertices put on those lines (absent when 0).
    #[serde(skip_serializing_if = "is_zero")]
    pub crease_patches: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub crease_lines: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub crease_corners: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub crease_vertices: usize,
    /// Patches with two or more crease ends on their border that were still filled in one piece, by reason
    /// (`unpaired`, `unpaired_not_3`, `corner_rejected`, `loop_not_simple`, `loop_size`, `ends_lt_2`, `split_failed`,
    /// `subloop_size`, `cut_edge_exists`, `subloop_dp_failed`; FYM-F1: `pierced` = the piecewise fill crossed more kept
    /// faces than the one-piece fill the seal checked, so the one-piece fill is kept; absent when empty).
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub crease_declined: std::collections::BTreeMap<String, usize>,
    /// FYM-F1: relaxation swaps refused because their two new triangles crossed more kept faces than the two old ones
    /// (absent when 0).
    #[serde(skip_serializing_if = "is_zero")]
    pub relax_pierce_refused: usize,
}

struct Patch {
    tris: Vec<[u32; 3]>,
    alive: Vec<bool>,
    /// directed half-edge (a, b) -> face
    he: HashMap<(u32, u32), usize>,
}

impl Patch {
    fn add(&mut self, t: [u32; 3]) -> usize {
        let f = self.tris.len();
        self.tris.push(t);
        self.alive.push(true);
        for k in 0..3 {
            self.he.insert((t[k], t[(k + 1) % 3]), f);
        }
        f
    }
    fn kill(&mut self, f: usize) {
        self.alive[f] = false;
        let t = self.tris[f];
        for k in 0..3 {
            if self.he.get(&(t[k], t[(k + 1) % 3])) == Some(&f) {
                self.he.remove(&(t[k], t[(k + 1) % 3]));
            }
        }
    }
}

/// Global state shared by the patches: positions, densities, and every undirected edge of the mesh that touches a
/// fill vertex (kept edges + fill edges), so a swap never creates an edge that exists elsewhere.
struct Ctx<'a> {
    pos: &'a mut Vec<V3>,
    sigma: HashMap<u32, f64>,
    edges: HashSet<u64>,
    /// FYM-F1: kept faces near the fill (None: none near, or no guard)
    near: Option<NearKept>,
    /// FYM-F1: relaxation swaps refused because they crossed more kept faces
    pierce_refused: usize,
}

fn opp(t: &[u32; 3], a: u32, b: u32) -> u32 {
    t.iter().copied().find(|&x| x != a && x != b).unwrap_or(a)
}

/// d strictly inside the smallest sphere through a, b, c (centre: the circumcentre in the triangle's plane).
fn in_circumsphere(a: V3, b: V3, c: V3, d: V3) -> bool {
    let (ab, ac) = (sub(b, a), sub(c, a));
    let n = cross(ab, ac);
    let n2 = norm2(n);
    if n2 < 1e-300 || !n2.is_finite() {
        return false;
    }
    // circumcentre: a + ((|ac|^2 (n x ab)) + (|ab|^2 (ac x n))) / (2 |n|^2)
    let num = add(scale(cross(n, ab), norm2(ac)), scale(cross(ac, n), norm2(ab)));
    let cc = add(a, scale(num, 0.5 / n2));
    if !cc.iter().all(|x| x.is_finite()) {
        return false;
    }
    let r2 = dist2(cc, a);
    r2.is_finite() && dist2(cc, d) < r2 * (1.0 - 1e-12)
}

fn seg_tri_hit(p0: V3, p1: V3, a: V3, b: V3, c: V3) -> bool {
    let d = sub(p1, p0);
    let e1 = sub(b, a);
    let e2 = sub(c, a);
    let h = cross(d, e2);
    let det = dot(e1, h);
    // FYM-H2: a segment parallel to the triangle's plane (relative to the lengths involved) does not pierce it; the
    // absolute 1e-300 floor alone turned floating-point noise on segments lying IN the plane (a kept edge on a
    // restored crease line next to a fill face) into random hits
    if det.abs() <= 1e-12 * norm(d) * norm(e1) * norm(e2) || det.abs() < 1e-300 || !det.is_finite() {
        return false;
    }
    let inv = 1.0 / det;
    let s = sub(p0, a);
    let u = dot(s, h) * inv;
    if !(1e-9..=1.0 - 1e-9).contains(&u) {
        return false;
    }
    let qv = cross(s, e1);
    let v = dot(d, qv) * inv;
    if v < 1e-9 || u + v > 1.0 - 1e-9 {
        return false;
    }
    let t = dot(e2, qv) * inv;
    t > 1e-9 && t < 1.0 - 1e-9
}

fn tri_tri_hit(a: [V3; 3], b: [V3; 3]) -> bool {
    for k in 0..3 {
        if seg_tri_hit(a[k], a[(k + 1) % 3], b[0], b[1], b[2])
            || seg_tri_hit(b[k], b[(k + 1) % 3], a[0], a[1], a[2])
        {
            return true;
        }
    }
    false
}

#[inline]
fn tri_box(a: [V3; 3]) -> (V3, V3) {
    let mut lo = a[0];
    let mut hi = a[0];
    for p in &a[1..] {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    (lo, hi)
}

/// FYM-F1 (review LA2-1 / LA2-2): the kept faces near the fill, for the pierce tests that run BEFORE the fairing: a
/// crease plan (FYM-H2) whose piecewise fill crosses more kept faces than the seal's one-piece fill is declined, and a
/// relaxation swap whose two new triangles cross more kept faces than the two old ones is refused. The fairing's own
/// guard ([`revert_piercing_patches`]) only reverts what the fairing adds, so these two steps needed their own.
/// Kept faces are taken when their box meets a patch's box grown by a quarter of the patch diagonal (a restored
/// crease corner lies at most 15 % of the hole diameter outside the loop, [`corner_point`]); a 16^3 grid over the
/// grown boxes filters them, so the BVH holds only the hole neighbourhoods.
struct NearKept {
    bvh: crate::bvh::Bvh,
    /// local vertex -> mesh vertex
    orig: Vec<u32>,
}

impl NearKept {
    fn build(pos: &[V3], kept: &[[u32; 3]], fills: &[[u32; 3]], groups: &[Vec<usize>]) -> Option<NearKept> {
        let mut boxes: Vec<(V3, V3)> = Vec::with_capacity(groups.len());
        for g in groups {
            let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
            for &f in g {
                let (a, b) = tri_box(fills[f].map(|v| pos[v as usize]));
                for k in 0..3 {
                    lo[k] = lo[k].min(a[k]);
                    hi[k] = hi[k].max(b[k]);
                }
            }
            let m = 0.25 * dist(lo, hi);
            boxes.push((lo.map(|x| x - m), hi.map(|x| x + m)));
        }
        let (mut ulo, mut uhi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for (a, b) in &boxes {
            for k in 0..3 {
                ulo[k] = ulo[k].min(a[k]);
                uhi[k] = uhi[k].max(b[k]);
            }
        }
        if !(0..3).all(|k| ulo[k].is_finite() && uhi[k].is_finite()) {
            return None;
        }
        const G: usize = 16;
        let ext = [0, 1, 2].map(|k| (uhi[k] - ulo[k]).max(1e-30));
        let cells = |lo: V3, hi: V3| -> ([usize; 3], [usize; 3]) {
            let c = |x: f64, k: usize| (((x - ulo[k]) / ext[k]) * G as f64).floor().clamp(0.0, (G - 1) as f64) as usize;
            ([c(lo[0], 0), c(lo[1], 1), c(lo[2], 2)], [c(hi[0], 0), c(hi[1], 1), c(hi[2], 2)])
        };
        let mut grid = vec![false; G * G * G];
        for (a, b) in &boxes {
            let (c0, c1) = cells(*a, *b);
            for iz in c0[2]..=c1[2] {
                for iy in c0[1]..=c1[1] {
                    for ix in c0[0]..=c1[0] {
                        grid[(iz * G + iy) * G + ix] = true;
                    }
                }
            }
        }
        let mut vmap: HashMap<u32, u32> = HashMap::new();
        let (mut lpos, mut orig, mut ltri): (Vec<V3>, Vec<u32>, Vec<[u32; 3]>) = (Vec::new(), Vec::new(), Vec::new());
        for (i, &t) in kept.iter().enumerate() {
            if i & 0x3FFF == 0 {
                crate::progress::checkpoint();
            }
            let (a, b) = tri_box(t.map(|v| pos[v as usize]));
            if (0..3).any(|k| b[k] < ulo[k] || a[k] > uhi[k]) {
                continue;
            }
            let (c0, c1) = cells(a, b);
            let hit = (c0[2]..=c1[2]).any(|iz| (c0[1]..=c1[1]).any(|iy| (c0[0]..=c1[0]).any(|ix| grid[(iz * G + iy) * G + ix])));
            if hit {
                ltri.push(t.map(|v| {
                    *vmap.entry(v).or_insert_with(|| {
                        lpos.push(pos[v as usize]);
                        orig.push(v);
                        (lpos.len() - 1) as u32
                    })
                }));
            }
        }
        if ltri.is_empty() {
            return None;
        }
        Some(NearKept { bvh: crate::bvh::Bvh::from_parts(lpos, ltri), orig })
    }

    /// Kept faces crossed by the triangle `t` (mesh vertex ids) at the positions `tri`, not counting kept faces that
    /// share a vertex with it (the faces around the loop).
    fn hits(&self, t: [u32; 3], tri: [V3; 3], cands: &mut Vec<u32>) -> usize {
        let (lo, hi) = tri_box(tri);
        self.bvh.query_box(lo, hi, cands);
        let (kt, kp) = (self.bvh.tris(), self.bvh.positions());
        cands
            .iter()
            .filter(|&&id| {
                let k = kt[id as usize];
                !k.iter().any(|&lv| t.contains(&self.orig[lv as usize]))
                    && tri_tri_hit(tri, [kp[k[0] as usize], kp[k[1] as usize], kp[k[2] as usize]])
            })
            .count()
    }
}

/// Revert any patch whose fairing introduced triangle-triangle intersections (fill-vs-kept or fill-vs-fill among
/// non-vertex-sharing triangle pairs). Uses a compacted local BVH over only the kept faces overlapping any faired
/// patch's combined (refined + faired) AABB so peak memory stays O(hole neighbourhood) even on 30M-tri meshes.
fn revert_piercing_patches(
    pos: &mut [V3],
    kept_faces: &[[u32; 3]],
    out: &[[u32; 3]],
    out_patch: &[usize],
    n_groups: usize,
    back: &HashMap<u32, V3>,
    bad: &mut [bool],
) {
    if bad.iter().all(|x| *x) || out.is_empty() {
        return;
    }
    // FYM-I14 progress: a sub-stage of `fill`; `count_hits` runs at most 4 times over the fill faces
    crate::progress::stage("fill.pierce_revert");
    for (f, t) in out.iter().enumerate() {
        if bad[out_patch[f]] {
            for &v in t {
                if let Some(&p0) = back.get(&v) {
                    pos[v as usize] = p0;
                }
            }
        }
    }
    let pos_before = |v: u32, pos_s: &[V3]| -> V3 { back.get(&v).copied().unwrap_or(pos_s[v as usize]) };
    let mut plo = vec![[f64::INFINITY; 3]; n_groups];
    let mut phi = vec![[f64::NEG_INFINITY; 3]; n_groups];
    let mut ulo = [f64::INFINITY; 3];
    let mut uhi = [f64::NEG_INFINITY; 3];
    for (f, t) in out.iter().enumerate() {
        let g = out_patch[f];
        if bad[g] {
            continue;
        }
        for &v in t {
            for p in [pos[v as usize], pos_before(v, pos)] {
                for k in 0..3 {
                    plo[g][k] = plo[g][k].min(p[k]);
                    phi[g][k] = phi[g][k].max(p[k]);
                    ulo[k] = ulo[k].min(p[k]);
                    uhi[k] = uhi[k].max(p[k]);
                }
            }
        }
    }
    if !ulo[0].is_finite() {
        return;
    }
    let ext = [0, 1, 2].map(|k| (uhi[k] - ulo[k]).max(1e-30));
    let cell_range = |blo: V3, bhi: V3| -> ([usize; 3], [usize; 3]) {
        let mut c0 = [0usize; 3];
        let mut c1 = [0usize; 3];
        for k in 0..3 {
            let a = (((blo[k] - ulo[k]) / ext[k]) * 8.0).floor().clamp(0.0, 7.0) as usize;
            let b = (((bhi[k] - ulo[k]) / ext[k]) * 8.0).floor().clamp(0.0, 7.0) as usize;
            c0[k] = a;
            c1[k] = b.max(a);
        }
        (c0, c1)
    };
    let mut grid = [false; 512];
    for ((&is_bad, &lo_g), &hi_g) in bad.iter().zip(&plo).zip(&phi) {
        if is_bad || !lo_g[0].is_finite() {
            continue;
        }
        let (c0, c1) = cell_range(lo_g, hi_g);
        for iz in c0[2]..=c1[2] {
            for iy in c0[1]..=c1[1] {
                for ix in c0[0]..=c1[0] {
                    grid[(iz * 8 + iy) * 8 + ix] = true;
                }
            }
        }
    }
    let mut near_kept: Vec<[u32; 3]> = Vec::new();
    for (i, &kt) in kept_faces.iter().enumerate() {
        if i & 0x3FFF == 0 {
            crate::progress::checkpoint();
        }
        let (klo, khi) = tri_box([pos[kt[0] as usize], pos[kt[1] as usize], pos[kt[2] as usize]]);
        if (0..3).any(|k| khi[k] < ulo[k] || klo[k] > uhi[k]) {
            continue;
        }
        let (c0, c1) = cell_range(klo, khi);
        let mut hit = false;
        'cells: for iz in c0[2]..=c1[2] {
            for iy in c0[1]..=c1[1] {
                for ix in c0[0]..=c1[0] {
                    if grid[(iz * 8 + iy) * 8 + ix] {
                        hit = true;
                        break 'cells;
                    }
                }
            }
        }
        if hit {
            near_kept.push(kt);
        }
    }
    let mut vmap: HashMap<u32, u32> = HashMap::new();
    let mut lpos: Vec<V3> = Vec::new();
    let mut lorig: Vec<u32> = Vec::new();
    let mut map_tri = |t: [u32; 3], pos_s: &[V3]| -> [u32; 3] {
        t.map(|v| {
            *vmap.entry(v).or_insert_with(|| {
                let id = lpos.len() as u32;
                lpos.push(pos_s[v as usize]);
                lorig.push(v);
                id
            })
        })
    };
    let lkept: Vec<[u32; 3]> = near_kept.iter().map(|&t| map_tri(t, pos)).collect();
    let lfill: Vec<[u32; 3]> = out.iter().map(|&t| map_tri(t, pos)).collect();
    let kept_bvh = crate::bvh::Bvh::from_parts(lpos.clone(), lkept);

    let n_fill = lfill.len();
    let count_hits = |cur_lpos: &[V3], check_mask: &[bool], call: usize| -> Vec<usize> {
        let fill_bvh = crate::bvh::Bvh::from_parts(cur_lpos.to_vec(), lfill.clone());
        let kt_tris = kept_bvh.tris();
        let kp_pos = kept_bvh.positions();
        let ft_tris = fill_bvh.tris();
        let mut counts = vec![0usize; n_groups];
        let mut cands = Vec::new();
        for (f, &lt) in lfill.iter().enumerate() {
            if f & 0x3FF == 0 {
                crate::progress::tick(call * n_fill + f, 4 * n_fill);
            }
            let g = out_patch[f];
            if !check_mask[g] {
                continue;
            }
            let tri_a = [cur_lpos[lt[0] as usize], cur_lpos[lt[1] as usize], cur_lpos[lt[2] as usize]];
            let (lo, hi) = tri_box(tri_a);
            kept_bvh.query_box(lo, hi, &mut cands);
            let hit_kept = cands.iter().any(|&id| {
                let kt = kt_tris[id as usize];
                !lt.iter().any(|v| kt.contains(v))
                    && tri_tri_hit(tri_a, [kp_pos[kt[0] as usize], kp_pos[kt[1] as usize], kp_pos[kt[2] as usize]])
            });
            if hit_kept {
                counts[g] += 1;
                continue;
            }
            fill_bvh.query_box(lo, hi, &mut cands);
            let hit_fill = cands.iter().any(|&id| {
                let j = id as usize;
                if j == f {
                    return false;
                }
                let ft = ft_tris[j];
                !lt.iter().any(|v| ft.contains(v))
                    && tri_tri_hit(tri_a, [cur_lpos[ft[0] as usize], cur_lpos[ft[1] as usize], cur_lpos[ft[2] as usize]])
            });
            if hit_fill {
                counts[g] += 1;
            }
        }
        counts
    };

    let active: Vec<bool> = bad.iter().map(|b| !*b).collect();
    let after = count_hits(&lpos, &active, 0);
    if after.iter().all(|&c| c == 0) {
        return;
    }
    let lpos_ref: Vec<V3> = lorig.iter().map(|&v| pos_before(v, pos)).collect();
    let suspect: Vec<bool> = bad.iter().zip(&after).map(|(&b, &a)| !b && a > 0).collect();
    let before = count_hits(&lpos_ref, &suspect, 1);
    let mut newly_reverted = false;
    for (((b_out, &sus), &af), &bf) in bad.iter_mut().zip(&suspect).zip(&after).zip(&before) {
        if sus && af > bf {
            *b_out = true;
            newly_reverted = true;
        }
    }
    if newly_reverted {
        for (f, t) in out.iter().enumerate() {
            if bad[out_patch[f]] {
                for &v in t {
                    if let Some(&p0) = back.get(&v) {
                        pos[v as usize] = p0;
                    }
                }
            }
        }
        if n_groups > 1 && bad.iter().any(|b| !*b) {
            let lpos_mix: Vec<V3> = lorig.iter().map(|&v| pos[v as usize]).collect();
            let rem: Vec<bool> = bad.iter().map(|b| !*b).collect();
            let before_rem = count_hits(&lpos_ref, &rem, 2);
            let after_mix = count_hits(&lpos_mix, &rem, 3);
            for (((b_out, &r), &af), &bf) in bad.iter_mut().zip(&rem).zip(&after_mix).zip(&before_rem) {
                if r && af > bf {
                    *b_out = true;
                }
            }
            for (f, t) in out.iter().enumerate() {
                if bad[out_patch[f]] {
                    for &v in t {
                        if let Some(&p0) = back.get(&v) {
                            pos[v as usize] = p0;
                        }
                    }
                }
            }
        }
    }
}

/// Swap the interior patch edge (a, b) when it is not locally Delaunay (Liepa's relaxation) and the swap is legal.
fn relax_edge(ctx: &mut Ctx, p: &mut Patch, a: u32, b: u32) -> bool {
    let (Some(&f1), Some(&f2)) = (p.he.get(&(a, b)), p.he.get(&(b, a))) else { return false };
    if f1 == f2 {
        return false;
    }
    let c = opp(&p.tris[f1], a, b);
    let d = opp(&p.tris[f2], a, b);
    if c == d || c == a || c == b || d == a || d == b {
        return false;
    }
    let pp = |v: u32| ctx.pos[v as usize];
    if !in_circumsphere(pp(a), pp(b), pp(c), pp(d)) {
        return false;
    }
    if ctx.edges.contains(&key(c, d)) {
        return false;
    }
    // new faces (a, d, c) and (d, b, c): both non-degenerate, not folded against the old pair
    let n_old = add(tri_normal_raw(pp(a), pp(b), pp(c)), tri_normal_raw(pp(b), pp(a), pp(d)));
    let n1 = tri_normal_raw(pp(a), pp(d), pp(c));
    let n2 = tri_normal_raw(pp(d), pp(b), pp(c));
    let (l1, l2) = (norm(n1), norm(n2));
    if l1 < 1e-300 || l2 < 1e-300 || dot(n1, n2) <= 0.0 || dot(n1, n_old) <= 0.0 || dot(n2, n_old) <= 0.0 {
        return false;
    }
    // also refuse a swap that makes a near-zero angle face (relative area vs longest edge^2)
    let thin = |x: V3, y: V3, z: V3, l: f64| l / dist2(x, y).max(dist2(y, z)).max(dist2(z, x)).max(1e-300) < 1e-9;
    if thin(pp(a), pp(d), pp(c), l1) || thin(pp(d), pp(b), pp(c), l2) {
        return false;
    }
    // FYM-F1 (review LA2-2): a swap of a non-planar quad moves the surface; refuse it when the two new triangles cross
    // more kept faces than the two old ones (the fairing guard reverts only what the fairing adds)
    if let Some(nk) = &ctx.near {
        let mut cands = Vec::new();
        let mut h = |t: [u32; 3]| nk.hits(t, t.map(pp), &mut cands);
        let (old, new) = (h(p.tris[f1]) + h(p.tris[f2]), h([a, d, c]) + h([d, b, c]));
        if new > old {
            ctx.pierce_refused += 1;
            return false;
        }
    }
    p.kill(f1);
    p.kill(f2);
    p.add([a, d, c]);
    p.add([d, b, c]);
    ctx.edges.remove(&key(a, b));
    ctx.edges.insert(key(c, d));
    true
}

fn relax_all(ctx: &mut Ctx, p: &mut Patch) -> usize {
    let mut swaps = 0;
    for _ in 0..MAX_RELAX_SWEEPS {
        crate::progress::checkpoint();
        let mut any = false;
        for f in 0..p.tris.len() {
            if !p.alive[f] {
                continue;
            }
            let t = p.tris[f];
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                if a < b && p.alive[f] && relax_edge(ctx, p, a, b) {
                    swaps += 1;
                    any = true;
                    break;
                }
            }
        }
        if !any {
            break;
        }
    }
    swaps
}

/// Liepa's refinement of one patch. Returns (new vertices, swaps, capped).
fn refine_patch(ctx: &mut Ctx, p: &mut Patch, budget: usize) -> (usize, usize, bool) {
    let (mut added, mut swaps) = (0usize, 0usize);
    for _ in 0..MAX_ROUNDS {
        crate::progress::checkpoint();
        let mut split_any = false;
        let n_now = p.tris.len();
        for f in 0..n_now {
            if !p.alive[f] {
                continue;
            }
            if added >= budget {
                return (added, swaps, true);
            }
            let t = p.tris[f];
            let v = [ctx.pos[t[0] as usize], ctx.pos[t[1] as usize], ctx.pos[t[2] as usize]];
            let s = [ctx.sigma[&t[0]], ctx.sigma[&t[1]], ctx.sigma[&t[2]]];
            let c = scale(add(add(v[0], v[1]), v[2]), 1.0 / 3.0);
            let sc = (s[0] + s[1] + s[2]) / 3.0;
            let split = (0..3).all(|m| {
                let d = ALPHA * dist(c, v[m]);
                d > sc && d > s[m]
            });
            if !split {
                continue;
            }
            let id = ctx.pos.len() as u32;
            ctx.pos.push(c);
            ctx.sigma.insert(id, sc);
            p.kill(f);
            for k in 0..3 {
                p.add([t[k], t[(k + 1) % 3], id]);
                ctx.edges.insert(key(t[k], id));
            }
            added += 1;
            split_any = true;
            for k in 0..3 {
                if relax_edge(ctx, p, t[k], t[(k + 1) % 3]) {
                    swaps += 1;
                }
            }
        }
        if !split_any {
            break;
        }
        swaps += relax_all(ctx, p);
    }
    (added, swaps, false)
}


// ------------------------------------------------------------------------------------------------ FYM-H2 creases

/// FYM-H2: a kept edge arriving at a hole loop is a crease when its dihedral angle (between the two face normals)
/// exceeds this many degrees (the classic dihedral threshold of `features::detect_features`, 30 degrees as in its
/// tests and the Python binding examples).
pub const CREASE_DEG: f64 = 30.0;
/// Two crease ends pair across the hole when each one's direction into the hole is within this angle (degrees) of
/// the chord to the other end, and their signed dihedrals differ by at most [`CREASE_PAIR_DIHEDRAL_DEG`].
pub const CREASE_PAIR_DEG: f64 = 35.0;
pub const CREASE_PAIR_DIHEDRAL_DEG: f64 = 30.0;
/// Bounds of the piecewise fill: loops longer than this are filled as one piece; a sub-loop longer than
/// [`CREASE_MAX_SUBLOOP`] (O(n^3) triangulation) cancels the split of its patch.
pub const CREASE_MAX_LOOP: usize = 1500;
pub const CREASE_MAX_SUBLOOP: usize = 400;

fn is_zero(x: &usize) -> bool {
    *x == 0
}

/// The kept faces around the fill (two rings of faces around every fill vertex): enough to follow a crease line two
/// edges back from the hole loop.
struct KeptLocal {
    tri: Vec<[u32; 3]>,
    /// directed half-edge -> index into `tri`
    he: HashMap<(u32, u32), usize>,
    /// sorted one-ring over `tri`
    ring: HashMap<u32, Vec<u32>>,
}

impl KeptLocal {
    fn build(kept: &[[u32; 3]], fill_verts: &HashSet<u32>) -> KeptLocal {
        let mut r1: HashSet<u32> = fill_verts.clone();
        for t in kept {
            if t.iter().any(|v| fill_verts.contains(v)) {
                r1.extend(t.iter().copied());
            }
        }
        let mut kl = KeptLocal { tri: Vec::new(), he: HashMap::new(), ring: HashMap::new() };
        for t in kept {
            if t.iter().any(|v| r1.contains(v)) {
                let f = kl.tri.len();
                kl.tri.push(*t);
                for k in 0..3 {
                    let (a, b) = (t[k], t[(k + 1) % 3]);
                    kl.he.insert((a, b), f);
                    kl.ring.entry(a).or_default().push(b);
                    kl.ring.entry(b).or_default().push(a);
                }
            }
        }
        for l in kl.ring.values_mut() {
            l.sort_unstable();
            l.dedup();
        }
        kl
    }

    /// Signed dihedral angle (degrees) of the kept edge (a, b): + convex, - concave; None unless both sides exist.
    fn dihedral(&self, pos: &[V3], a: u32, b: u32) -> Option<f64> {
        let (&f1, &f2) = (self.he.get(&(a, b))?, self.he.get(&(b, a))?);
        if f1 == f2 {
            return None;
        }
        let (t1, t2) = (self.tri[f1], self.tri[f2]);
        let p = |v: u32| pos[v as usize];
        let n1 = normalize(tri_normal_raw(p(t1[0]), p(t1[1]), p(t1[2])));
        let n2 = normalize(tri_normal_raw(p(t2[0]), p(t2[1]), p(t2[2])));
        if norm(n1) == 0.0 || norm(n2) == 0.0 {
            return None;
        }
        let th = dot(n1, n2).clamp(-1.0, 1.0).acos().to_degrees();
        let c1 = scale(add(add(p(t1[0]), p(t1[1])), p(t1[2])), 1.0 / 3.0);
        let c2 = scale(add(add(p(t2[0]), p(t2[1])), p(t2[2])), 1.0 / 3.0);
        Some(if dot(n1, sub(c2, c1)) < 0.0 { th } else { -th })
    }
}

/// A crease arriving at loop vertex `a`: (unit direction INTO the hole, signed dihedral in degrees). A crease is a
/// kept edge (x, a) with dihedral above [`CREASE_DEG`] continued by a second crease edge (y, x) of the same sign
/// running the same way (within [`CREASE_PAIR_DEG`]): a feature LINE, not one noisy edge. The direction is the
/// second-order backward difference 3a - 4x + y (exact on a straight line, second order on a curve). Of several
/// candidates the sharpest wins.
fn crease_at(pos: &[V3], kl: &KeptLocal, a: u32, on_loop: &HashSet<u32>) -> Option<(V3, f64)> {
    let p = |v: u32| pos[v as usize];
    let cos_pair = CREASE_PAIR_DEG.to_radians().cos();
    let mut best: Option<(V3, f64)> = None;
    for &x in kl.ring.get(&a)? {
        if on_loop.contains(&x) {
            continue;
        }
        let Some(s1) = kl.dihedral(pos, a, x) else { continue };
        if s1.abs() < CREASE_DEG {
            continue;
        }
        let d1 = normalize(sub(p(a), p(x)));
        let mut chain: Option<(f64, u32)> = None;
        for &y in kl.ring.get(&x).map(|l| l.as_slice()).unwrap_or(&[]) {
            if y == a {
                continue;
            }
            let Some(s2) = kl.dihedral(pos, x, y) else { continue };
            if s2.abs() < CREASE_DEG || s2.signum() != s1.signum() {
                continue;
            }
            let c = dot(normalize(sub(p(x), p(y))), d1);
            if c > cos_pair && chain.is_none_or(|b| c > b.0) {
                chain = Some((c, y));
            }
        }
        let Some((_, y)) = chain else { continue };
        let (lx, ly) = (dist(p(a), p(x)), dist(p(x), p(y)));
        let t = if lx > 0.5 * ly && lx < 2.0 * ly {
            normalize(add(sub(scale(p(a), 3.0), scale(p(x), 4.0)), p(y)))
        } else {
            d1
        };
        if norm(t) == 0.0 || !t.iter().all(|v| v.is_finite()) {
            continue;
        }
        if best.is_none_or(|b| s1.abs() > b.1.abs()) {
            best = Some((t, s1));
        }
    }
    best
}

/// Greedy pairing of crease ends across one loop of `n` vertices: (loop index, direction into the hole, signed
/// dihedral). A pair needs both directions within [`CREASE_PAIR_DEG`] of the chord, the same dihedral sign, dihedrals
/// within [`CREASE_PAIR_DIHEDRAL_DEG`], at least two loop edges on each side, and must not cross a chosen pair. Best
/// alignment first; ties by loop index. Returns pairs (i, j) of positions in `ends`.
fn pair_creases(pos: &[V3], q: &[u32], ends: &[(usize, V3, f64)]) -> Vec<(usize, usize)> {
    let n = q.len();
    let cos_pair = CREASE_PAIR_DEG.to_radians().cos();
    let mut cand: Vec<(f64, usize, usize)> = Vec::new();
    for i in 0..ends.len() {
        for j in i + 1..ends.len() {
            let (ia, ta, sa) = ends[i];
            let (ib, tb, sb) = ends[j];
            let d = (ib + n - ia) % n;
            if d < 2 || n - d < 2 || sa.signum() != sb.signum() || (sa - sb).abs() > CREASE_PAIR_DIHEDRAL_DEG {
                continue;
            }
            let c = sub(pos[q[ib] as usize], pos[q[ia] as usize]);
            if norm(c) == 0.0 {
                continue;
            }
            let c = normalize(c);
            let (ca, cb) = (dot(ta, c), -dot(tb, c));
            if ca > cos_pair && cb > cos_pair {
                cand.push((ca + cb, i, j));
            }
        }
    }
    cand.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut used = vec![false; ends.len()];
    let mut out: Vec<(usize, usize)> = Vec::new();
    // strictly between i and j going forward around the loop
    let between = |i: usize, j: usize, k: usize| -> bool { !(k + n - i).is_multiple_of(n) && (k + n - i) % n < (j + n - i) % n };
    for &(_, i, j) in &cand {
        if used[i] || used[j] {
            continue;
        }
        let (a, b) = (ends[i].0, ends[j].0);
        let crosses = out.iter().any(|&(k, l)| between(a, b, ends[k].0) != between(a, b, ends[l].0));
        if crosses {
            continue;
        }
        used[i] = true;
        used[j] = true;
        out.push((i, j));
    }
    out
}

/// Least-squares meeting point of three crease lines (corner restoration in the spirit of Attene, Falcidieno, Rossignac
/// and Spagnuolo, "Edge-Sharpener", SGP 2003: the sharp corner lies where the extrapolated features meet). Accepted when it lies ahead on every line and within 15 % of
/// the mean run of every line.
fn corner_point(p: [V3; 3], t: [V3; 3], diam: f64) -> Option<V3> {
    let mut a = [[0.0f64; 3]; 3];
    let mut b = [0.0f64; 3];
    for k in 0..3 {
        for r in 0..3 {
            for c in 0..3 {
                let m = f64::from(u8::from(r == c)) - t[k][r] * t[k][c];
                a[r][c] += m;
                b[r] += m * p[k][c];
            }
        }
    }
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if det.abs() < 1e-6 {
        return None;
    }
    let solve = |col: usize| -> f64 {
        let mut m = a;
        for r in 0..3 {
            m[r][col] = b[r];
        }
        (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
            / det
    };
    let c = [solve(0), solve(1), solve(2)];
    let s: Vec<f64> = (0..3).map(|k| dot(sub(c, p[k]), t[k])).collect();
    let ms = s.iter().sum::<f64>() / 3.0;
    if s.iter().any(|&x| x <= 0.0 || x > 2.0 * diam) {
        return None;
    }
    for k in 0..3 {
        let off = norm(sub(sub(c, p[k]), scale(t[k], s[k])));
        if off > 0.15 * ms {
            return None;
        }
    }
    c.iter().all(|v| v.is_finite()).then_some(c)
}

/// Minimum-area triangulation of one sub-loop (fill orientation, Liepa-style O(n^3) DP over the polygon), every
/// triangle facing the loop's Newell normal; `exists` refuses a diagonal that is already an edge.
fn subloop_dp(p: &dyn Fn(u32) -> V3, q: &[u32], exists: &dyn Fn(u32, u32) -> bool) -> Option<Vec<[u32; 3]>> {
    let n = q.len();
    if n < 3 {
        return None;
    }
    let mut nl = [0.0f64; 3];
    for i in 0..n {
        nl = add(nl, cross(p(q[i]), p(q[(i + 1) % n])));
    }
    let nl = normalize(nl);
    let idx = |i: usize, k: usize| i * n + k;
    let mut w = vec![f64::INFINITY; n * n];
    let mut lam = vec![u32::MAX; n * n];
    for i in 0..n - 1 {
        w[idx(i, i + 1)] = 0.0;
    }
    for len in 2..n {
        crate::progress::checkpoint();
        for i in 0..n - len {
            let k = i + len;
            if !(i == 0 && k == n - 1) && (q[i] == q[k] || exists(q[i], q[k])) {
                continue;
            }
            let (mut best, mut bm) = (f64::INFINITY, u32::MAX);
            for m in i + 1..k {
                let (a, b) = (w[idx(i, m)], w[idx(m, k)]);
                if !a.is_finite() || !b.is_finite() {
                    continue;
                }
                let raw = tri_normal_raw(p(q[i]), p(q[m]), p(q[k]));
                let ar = 0.5 * norm(raw);
                if ar < 1e-20 || dot(raw, nl) <= 0.0 {
                    continue;
                }
                let c = a + b + ar;
                if c < best {
                    best = c;
                    bm = m as u32;
                }
            }
            w[idx(i, k)] = best;
            lam[idx(i, k)] = bm;
        }
    }
    if lam[idx(0, n - 1)] == u32::MAX {
        return None;
    }
    let mut out = Vec::with_capacity(n - 2);
    let mut stack = vec![(0usize, n - 1)];
    while let Some((i, k)) = stack.pop() {
        if k <= i + 1 {
            continue;
        }
        let m = lam[idx(i, k)] as usize;
        out.push([q[i], q[m], q[k]]);
        stack.push((i, m));
        stack.push((m, k));
    }
    Some(out)
}

/// The piecewise fill of one patch: new crease vertices (ids `base..`, with their densities), the triangulated
/// sub-patches, every vertex on a restored crease line (ends, polyline, corner), the edges the old patch had inside
/// and the edges the new sub-patches use.
struct CreasePlan {
    new_pos: Vec<V3>,
    new_sigma: Vec<f64>,
    subs: Vec<Vec<[u32; 3]>>,
    crease: Vec<u32>,
    lines: usize,
    corners: usize,
    old_inner: Vec<u64>,
    new_edges: Vec<u64>,
}

/// FYM-F1 (review LA2-1): true when the plan's sub-loop fills (with the restored crease / corner vertices) cross more
/// kept faces than the patch's one-piece fill `p`.
fn plan_pierces(ctx: &Ctx, p: &Patch, plan: &CreasePlan) -> bool {
    let Some(nk) = &ctx.near else { return false };
    let base = ctx.pos.len() as u32;
    let at = |v: u32| if v < base { ctx.pos[v as usize] } else { plan.new_pos[(v - base) as usize] };
    let mut cands = Vec::new();
    let one: usize = p.tris.iter().zip(&p.alive).filter(|x| *x.1).map(|(t, _)| nk.hits(*t, t.map(at), &mut cands)).sum();
    let piecewise: usize = plan.subs.iter().flatten().map(|t| nk.hits(*t, t.map(at), &mut cands)).sum();
    piecewise > one
}

/// FYM-H2 piecewise hole filling (Jun 2005, "A piecewise hole filling algorithm in reverse engineering": split the
/// hole along the feature curves that cross it, fill each piece on its own). Crease ends on the patch's loop are
/// found with the dihedral threshold, paired across the hole by direction and dihedral sign, joined by a cubic
/// Hermite polyline (end tangents = the arriving crease directions, spacing = the loop density); three unpaired ends
/// whose lines meet ahead of them are joined at that corner. Unpaired ends end smoothly (no constraint). None when the
/// patch has no pair / corner, its boundary is not one simple loop, or a bound is hit.
fn crease_plan(ctx: &Ctx, kl: &KeptLocal, p: &Patch) -> Result<CreasePlan, Option<&'static str>> {
    // the patch's boundary loop in fill orientation: fill half-edges whose twin is not in the patch
    let mut next: HashMap<u32, u32> = HashMap::new();
    let mut nb = 0usize;
    let mut pinched = false;
    for (f, t) in p.tris.iter().enumerate() {
        if !p.alive[f] {
            continue;
        }
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if !p.he.contains_key(&(b, a)) {
                nb += 1;
                pinched |= next.insert(a, b).is_some();
            }
        }
    }
    // not a crease hole at all (fewer than two crease ends on its border): no plan, nothing to report
    {
        let bv: HashSet<u32> = next.keys().copied().chain(next.values().copied()).collect();
        if bv.iter().filter(|&&a| crease_at(&ctx.pos[..], kl, a, &bv).is_some()).take(2).count() < 2 {
            return Err(None);
        }
    }
    if pinched {
        return Err(Some("loop_not_simple"));
    }
    if !(4..=CREASE_MAX_LOOP).contains(&nb) {
        return Err(Some("loop_size"));
    }
    let start = *next.keys().min().ok_or(Some("loop_not_simple"))?;
    let mut q = vec![start];
    let mut v = next[&start];
    while v != start {
        if q.len() > nb {
            return Err(Some("loop_not_simple"));
        }
        q.push(v);
        v = *next.get(&v).ok_or(Some("loop_not_simple"))?;
    }
    if q.len() != nb {
        return Err(Some("loop_not_simple"));
    }
    let n = q.len();
    let pos: &[V3] = &ctx.pos[..];
    let on_loop: HashSet<u32> = q.iter().copied().collect();
    let ends: Vec<(usize, V3, f64)> =
        (0..n).filter_map(|i| crease_at(pos, kl, q[i], &on_loop).map(|(t, s)| (i, t, s))).collect();
    // a coarse loop can run ALONG the crease for some edges before it turns away (CAD meshes: the cut follows the
    // long feature-edge triangles); the crease enters the hole where the loop leaves the line, so each end walks on
    // along loop edges that continue its direction (within 10 degrees)
    let cos_adv = 10f64.to_radians().cos();
    let mut ends = ends;
    for e in ends.iter_mut() {
        for _ in 0..n {
            let a = pos[q[e.0] as usize];
            let step = [(e.0 + 1) % n, (e.0 + n - 1) % n].into_iter().find(|&k| {
                let d = sub(pos[q[k] as usize], a);
                norm(d) > 0.0 && dot(normalize(d), e.1) > cos_adv
            });
            match step {
                Some(k) => e.0 = k,
                None => break,
            }
        }
    }
    ends.sort_by_key(|e| e.0);
    ends.dedup_by_key(|e| e.0);
    if ends.len() < 2 {
        return Err(Some("ends_lt_2"));
    }
    let pairs = pair_creases(pos, &q, &ends);
    let sig = |v: u32| ctx.sigma.get(&v).copied().unwrap_or(0.0);
    let base = pos.len() as u32;
    let mut new_pos: Vec<V3> = Vec::new();
    let mut new_sigma: Vec<f64> = Vec::new();
    // cuts: (u, interior path ids u -> w, w)
    let mut cuts: Vec<(u32, Vec<u32>, u32)> = Vec::new();
    let mut crease: Vec<u32> = Vec::new();
    let mut corners = 0usize;
    let push = |np: &mut Vec<V3>, ns: &mut Vec<f64>, x: V3, s: f64| -> u32 {
        np.push(x);
        ns.push(s);
        base + np.len() as u32 - 1
    };
    let segs = |l: f64, s: f64| -> usize { if s > 0.0 { ((l / s).round() as usize).clamp(1, 4096) } else { 1 } };
    for &(i, j) in &pairs {
        let (ia, ta, _) = ends[i];
        let (ib, tb, _) = ends[j];
        let (a, b) = (q[ia], q[ib]);
        let (pa, pb) = (pos[a as usize], pos[b as usize]);
        let l = dist(pa, pb);
        let (sa, sb) = (sig(a), sig(b));
        let m = segs(l, 0.5 * (sa + sb));
        let mut path = Vec::with_capacity(m.saturating_sub(1));
        for k in 1..m {
            let s = k as f64 / m as f64;
            let (s2, s3) = (s * s, s * s * s);
            let (h00, h10, h01, h11) = (2.0 * s3 - 3.0 * s2 + 1.0, s3 - 2.0 * s2 + s, -2.0 * s3 + 3.0 * s2, s3 - s2);
            let x = add(add(scale(pa, h00), scale(ta, h10 * l)), add(scale(pb, h01), scale(tb, -h11 * l)));
            path.push(push(&mut new_pos, &mut new_sigma, x, sa + s * (sb - sa)));
        }
        crease.push(a);
        crease.push(b);
        crease.extend(path.iter().copied());
        cuts.push((a, path, b));
    }
    if pairs.is_empty() {
        // corner: exactly three unpaired crease ends whose lines meet ahead of them
        if ends.len() != 3 {
            return Err(Some(if ends.len() == 2 { "unpaired" } else { "unpaired_not_3" }));
        }
        let pe: [V3; 3] = [0, 1, 2].map(|k| pos[q[ends[k].0] as usize]);
        let te: [V3; 3] = [0, 1, 2].map(|k| ends[k].1);
        let diam = (0..3).flat_map(|a| (0..3).map(move |b| (a, b))).map(|(a, b)| dist(pe[a], pe[b])).fold(0.0f64, f64::max);
        let c = corner_point(pe, te, diam).ok_or(Some("corner_rejected"))?;
        let sc = (0..3).map(|k| sig(q[ends[k].0])).sum::<f64>() / 3.0;
        let cid = push(&mut new_pos, &mut new_sigma, c, sc);
        let mut legs: Vec<Vec<u32>> = Vec::new();
        for k in 0..3 {
            let v = q[ends[k].0];
            let m = segs(dist(pe[k], c), 0.5 * (sig(v) + sc));
            let leg: Vec<u32> = (1..m)
                .map(|s| {
                    let f = s as f64 / m as f64;
                    push(&mut new_pos, &mut new_sigma, lerp(pe[k], c, f), sig(v) + f * (sc - sig(v)))
                })
                .collect();
            crease.push(v);
            crease.extend(leg.iter().copied());
            legs.push(leg);
        }
        crease.push(cid);
        let (e0, e1, e2) = (q[ends[0].0], q[ends[1].0], q[ends[2].0]);
        let mut p01 = legs[0].clone();
        p01.push(cid);
        p01.extend(legs[1].iter().rev().copied());
        cuts.push((e0, p01, e1));
        cuts.push((e2, legs[2].clone(), cid));
        corners = 1;
    }
    // split the loop along the cuts
    let mut loops: Vec<Vec<u32>> = vec![q.clone()];
    for (u, path, w) in &cuts {
        let li = loops.iter().position(|l| l.iter().filter(|&&x| x == *u).count() == 1 && l.iter().filter(|&&x| x == *w).count() == 1).ok_or(Some("split_failed"))?;
        let l = loops.swap_remove(li);
        let m = l.len();
        let iu = l.iter().position(|x| x == u).ok_or(Some("split_failed"))?;
        let iw = l.iter().position(|x| x == w).ok_or(Some("split_failed"))?;
        // A: u .. w along the loop, back along the path; B: w .. u along the loop, then the path u -> w
        let mut a: Vec<u32> = (0..=(iw + m - iu) % m).map(|k| l[(iu + k) % m]).collect();
        a.extend(path.iter().rev().copied());
        let mut b: Vec<u32> = (0..=(iu + m - iw) % m).map(|k| l[(iw + k) % m]).collect();
        b.extend(path.iter().copied());
        if a.len() < 3 || b.len() < 3 {
            return Err(Some("split_failed"));
        }
        loops.push(a);
        loops.push(b);
    }
    if loops.iter().any(|l| l.len() > CREASE_MAX_SUBLOOP) {
        return Err(Some("subloop_size"));
    }
    // the old patch's inner edges go; the cut paths and the sub-patches' diagonals come
    let mut old_inner: Vec<u64> = Vec::new();
    for (f, t) in p.tris.iter().enumerate() {
        if !p.alive[f] {
            continue;
        }
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if a < b && p.he.contains_key(&(b, a)) {
                old_inner.push(key(a, b));
            }
        }
    }
    old_inner.sort_unstable();
    let mut added: HashSet<u64> = HashSet::new();
    for (u, path, w) in &cuts {
        let mut prev = *u;
        for &x in path.iter().chain(std::iter::once(w)) {
            let k = key(prev, x);
            if ctx.edges.contains(&k) && old_inner.binary_search(&k).is_err() {
                return Err(Some("cut_edge_exists"));
            }
            added.insert(k);
            prev = x;
        }
    }
    let pp = |v: u32| if v < base { pos[v as usize] } else { new_pos[(v - base) as usize] };
    let mut subs: Vec<Vec<[u32; 3]>> = Vec::with_capacity(loops.len());
    for l in &loops {
        let exists = |a: u32, b: u32| {
            let k = key(a, b);
            added.contains(&k) || (ctx.edges.contains(&k) && old_inner.binary_search(&k).is_err())
        };
        let tris = subloop_dp(&pp, l, &exists).ok_or(Some("subloop_dp_failed"))?;
        for t in &tris {
            for k in 0..3 {
                added.insert(key(t[k], t[(k + 1) % 3]));
            }
        }
        subs.push(tris);
    }
    let mut new_edges: Vec<u64> = added.into_iter().collect();
    new_edges.sort_unstable();
    crease.sort_unstable();
    crease.dedup();
    Ok(CreasePlan { new_pos, new_sigma, subs, crease, lines: pairs.len(), corners, old_inner, new_edges })
}

/// Uniform-umbrella fairing (Liepa §5): solve U^2 = 0 at the vertices `interior`; `nbrs` holds the sorted one-ring
/// of every interior vertex and every vertex adjacent to one. Returns (CG iterations max, relative residual max).
/// The same system as [`fair`], assembled (M = sum_w (1 / d_w) l_w l_w^T, l_w = row w of L restricted to the
/// interior columns) and solved by faer's sparse Cholesky (the solver `quad::pos_solve` and `field` use). None when
/// the factorisation fails (the caller falls back to CG).
fn fair_direct(pos: &mut [V3], interior: &[u32], nbrs: &HashMap<u32, Vec<u32>>) -> Option<f64> {
    use faer::sparse::{SparseColMat, Triplet};
    let n = interior.len();
    let idx: HashMap<u32, usize> = interior.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let mut s: Vec<u32> = interior.to_vec();
    let mut in_s: HashSet<u32> = s.iter().copied().collect();
    for &v in interior {
        for &w in &nbrs[&v] {
            if in_s.insert(w) {
                s.push(w);
            }
        }
    }
    let mut ent: Vec<(usize, usize, f64)> = Vec::new();
    let mut b = vec![[0.0f64; 3]; n];
    for &w in &s {
        let Some(l) = nbrs.get(&w) else { continue };
        let d = l.len() as f64;
        if d == 0.0 {
            continue;
        }
        // l_w over the interior: (column, coefficient); fixed part (L x_fixed)_w
        let mut lw: Vec<(usize, f64)> = Vec::with_capacity(l.len() + 1);
        let mut fx = [0.0f64; 3];
        match idx.get(&w) {
            Some(&i) => lw.push((i, -d)),
            None => fx = scale(pos[w as usize], -d),
        }
        for &x in l {
            match idx.get(&x) {
                Some(&i) => lw.push((i, 1.0)),
                None => fx = add(fx, pos[x as usize]),
            }
        }
        for &(i, ci) in &lw {
            for &(j, cj) in &lw {
                ent.push((i, j, ci * cj / d));
            }
            for c in 0..3 {
                b[i][c] -= ci * fx[c] / d;
            }
        }
    }
    ent.sort_unstable_by_key(|e| (e.1, e.0));
    let mut trips: Vec<Triplet<usize, usize, f64>> = Vec::with_capacity(ent.len() / 4);
    let mut k = 0;
    while k < ent.len() {
        let (r, c, mut v) = ent[k];
        k += 1;
        while k < ent.len() && ent[k].0 == r && ent[k].1 == c {
            v += ent[k].2;
            k += 1;
        }
        trips.push(Triplet::new(r, c, v));
    }
    drop(ent);
    let m = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &trips).ok()?;
    let llt = crate::spd::Llt::new(m.as_ref()).ok()?;
    let mut rhs = faer::Mat::<f64>::zeros(n, 3);
    for i in 0..n {
        for c in 0..3 {
            rhs[(i, c)] = b[i][c];
        }
    }
    let mut x = rhs;
    llt.solve_in_place(&mut x);
    if (0..n).any(|i| (0..3).any(|c| !x[(i, c)].is_finite())) {
        return None;
    }
    // relative residual |M x - b| / |b| (max over x, y, z)
    let mut res = 0.0f64;
    for c in 0..3 {
        let mut r: Vec<f64> = (0..n).map(|i| -b[i][c]).collect();
        for t in &trips {
            r[t.row] += t.val * x[(t.col, c)];
        }
        let bn = (0..n).map(|i| b[i][c] * b[i][c]).sum::<f64>().sqrt().max(1e-300);
        res = res.max(r.iter().map(|v| v * v).sum::<f64>().sqrt() / bn);
    }
    for (i, &v) in interior.iter().enumerate() {
        pos[v as usize] = [x[(i, 0)], x[(i, 1)], x[(i, 2)]];
    }
    Some(res)
}

fn fair(pos: &mut [V3], interior: &[u32], nbrs: &HashMap<u32, Vec<u32>>) -> (usize, f64) {
    let n = interior.len();
    if n == 0 {
        return (0, 0.0);
    }
    let idx: HashMap<u32, usize> = interior.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    // S = interior + their neighbours, in a fixed order
    let mut s: Vec<u32> = interior.to_vec();
    let mut in_s: HashSet<u32> = s.iter().copied().collect();
    for &v in interior {
        for &w in &nbrs[&v] {
            if in_s.insert(w) {
                s.push(w);
            }
        }
    }
    let sidx: HashMap<u32, usize> = s.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let deg: Vec<f64> = s.iter().map(|v| nbrs.get(v).map_or(0, |l| l.len()) as f64).collect();
    // (L y)_w for w in S where y lives on the interior (others zero) or on all vertices (fixed part)
    let lap_s = |val: &dyn Fn(u32) -> f64| -> Vec<f64> {
        s.iter()
            .enumerate()
            .map(|(k, &w)| match nbrs.get(&w) {
                Some(l) if !l.is_empty() => l.iter().map(|&x| val(x)).sum::<f64>() - deg[k] * val(w),
                _ => 0.0,
            })
            .collect()
    };
    // M y at interior row i = -z_i + sum_{n in N(i)} z_n / d_n   (z = L y; L symmetric, D^-1 weights)
    let apply_rows = |z: &[f64]| -> Vec<f64> {
        interior
            .iter()
            .map(|&v| {
                let zi = z[sidx[&v]];
                -zi + nbrs[&v].iter().map(|x| { let k = sidx[x]; if deg[k] > 0.0 { z[k] / deg[k] } else { 0.0 } }).sum::<f64>()
            })
            .collect()
    };
    // Jacobi preconditioner: M_ii = d_i + sum_n 1 / d_n
    let diag: Vec<f64> = interior
        .iter()
        .map(|&v| {
            let k = sidx[&v];
            deg[k] + nbrs[&v].iter().map(|x| { let d = deg[sidx[x]]; if d > 0.0 { 1.0 / d } else { 0.0 } }).sum::<f64>()
        })
        .map(|d: f64| if d > 0.0 { d } else { 1.0 })
        .collect();
    let (mut it_max, mut res_max) = (0usize, 0.0f64);
    for c in 0..3 {
        // b = -M x_fixed (interior entries zero)
        let zf = {
            let p = &*pos;
            lap_s(&|x: u32| if idx.contains_key(&x) { 0.0 } else { p[x as usize][c] })
        };
        let b: Vec<f64> = apply_rows(&zf).into_iter().map(|x| -x).collect();
        let mut x: Vec<f64> = interior.iter().map(|&v| pos[v as usize][c]).collect();
        let mv = |y: &[f64]| -> Vec<f64> {
            let z = lap_s(&|v: u32| idx.get(&v).map_or(0.0, |&i| y[i]));
            apply_rows(&z)
        };
        let ax = mv(&x);
        let mut r: Vec<f64> = (0..n).map(|i| b[i] - ax[i]).collect();
        let bn = b.iter().map(|v| v * v).sum::<f64>().sqrt().max(r.iter().map(|v| v * v).sum::<f64>().sqrt()).max(1e-300);
        let mut zv: Vec<f64> = (0..n).map(|i| r[i] / diag[i]).collect();
        let mut pdir = zv.clone();
        let mut rz: f64 = (0..n).map(|i| r[i] * zv[i]).sum();
        let mut it = 0;
        let mut rn = r.iter().map(|v| v * v).sum::<f64>().sqrt();
        while it < MAX_CG_ITERS && rn > CG_TOL * bn {
            let ap = mv(&pdir);
            let pap: f64 = (0..n).map(|i| pdir[i] * ap[i]).sum();
            if pap.abs() < 1e-300 {
                break;
            }
            let al = rz / pap;
            for i in 0..n {
                x[i] += al * pdir[i];
                r[i] -= al * ap[i];
            }
            for i in 0..n {
                zv[i] = r[i] / diag[i];
            }
            let rz2: f64 = (0..n).map(|i| r[i] * zv[i]).sum();
            let be = rz2 / rz.max(1e-300);
            rz = rz2;
            for i in 0..n {
                pdir[i] = zv[i] + be * pdir[i];
            }
            rn = r.iter().map(|v| v * v).sum::<f64>().sqrt();
            it += 1;
        }
        it_max = it_max.max(it);
        res_max = res_max.max(rn / bn);
        if x.iter().all(|v| v.is_finite()) {
            for (i, &v) in interior.iter().enumerate() {
                pos[v as usize][c] = x[i];
            }
        }
    }
    (it_max, res_max)
}

/// Refine (and with [`FillMode::Fair`] fair) the fill patches: `faces[first_fill..]` are fill faces (fill
/// orientation = the mesh's), `faces[..first_fill]` the kept surface. New vertices are pushed to `pos`; the fill
/// faces are rewritten in place (still after `first_fill`). `max_new` bounds the vertices added over the whole call.
/// With [`FillMode::Minimal`] nothing changes. With [`FillMode::Fair`] a patch that a crease crosses is filled
/// piecewise (FYM-H2, [`crease_plan`]): one sub-patch per side of the restored crease, each refined on its own and
/// faired with the crease line held as a boundary (the crease vertices' own umbrella rows are left out of the
/// energy, so no smoothness is asked ACROSS the crease).
pub fn refine_fair(pos: &mut Vec<V3>, faces: &mut Vec<[u32; 3]>, first_fill: usize, mode: FillMode, max_new: usize) -> FillStats {
    refine_fair_opt(pos, faces, first_fill, mode, max_new, true)
}

/// [`refine_fair`] with the FYM-H2 crease handling switchable (`crease = false`: the FYM-H1v fairing, kept for the
/// measurements that compare the two).
pub(crate) fn refine_fair_opt(
    pos: &mut Vec<V3>,
    faces: &mut Vec<[u32; 3]>,
    first_fill: usize,
    mode: FillMode,
    max_new: usize,
    crease: bool,
) -> FillStats {
    crate::progress::stage("fill");
    let mut st = FillStats { mode: format!("{mode:?}").to_lowercase(), fill_faces_in: faces.len().saturating_sub(first_fill), ..Default::default() };
    if mode == FillMode::Minimal || faces.len() <= first_fill {
        st.fill_faces = st.fill_faces_in;
        return st;
    }
    let fills: Vec<[u32; 3]> = faces[first_fill..].to_vec();
    let mut fill_verts: HashSet<u32> = HashSet::new();
    for t in &fills {
        fill_verts.extend(t.iter().copied());
    }
    // kept one-rings of the fill vertices (sorted, unique) and the kept edges among them
    let mut kept_nbrs: HashMap<u32, Vec<u32>> = HashMap::new();
    for t in &faces[..first_fill] {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if fill_verts.contains(&a) {
                kept_nbrs.entry(a).or_default().push(b);
            }
            if fill_verts.contains(&b) {
                kept_nbrs.entry(b).or_default().push(a);
            }
        }
    }
    for l in kept_nbrs.values_mut() {
        l.sort_unstable();
        l.dedup();
    }
    let mut edges: HashSet<u64> = HashSet::new();
    for (&a, l) in &kept_nbrs {
        for &b in l {
            edges.insert(key(a, b));
        }
    }
    for t in &fills {
        for k in 0..3 {
            edges.insert(key(t[k], t[(k + 1) % 3]));
        }
    }
    // densities: boundary = mean kept edge length; interior (fan centres) = mean over their fill neighbours that have one
    let mut sigma: HashMap<u32, f64> = HashMap::new();
    let mut fv_sorted: Vec<u32> = fill_verts.iter().copied().collect();
    fv_sorted.sort_unstable();
    for &v in &fv_sorted {
        if let Some(l) = kept_nbrs.get(&v) {
            if !l.is_empty() {
                let s = l.iter().map(|&w| dist(pos[v as usize], pos[w as usize])).sum::<f64>() / l.len() as f64;
                sigma.insert(v, s);
            }
        }
    }
    let mean_sigma = if sigma.is_empty() { 0.0 } else { fv_sorted.iter().filter_map(|v| sigma.get(v)).sum::<f64>() / sigma.len() as f64 };
    for &v in &fv_sorted {
        if !sigma.contains_key(&v) {
            let (mut s, mut c) = (0.0, 0usize);
            for t in fills.iter().filter(|t| t.contains(&v)) {
                for &w in t {
                    if let Some(x) = sigma.get(&w).filter(|_| kept_nbrs.contains_key(&w)) {
                        s += x;
                        c += 1;
                    }
                }
            }
            sigma.insert(v, if c > 0 { s / c as f64 } else { mean_sigma });
        }
    }
    // patches: fill faces joined across fill-fill edges (union-find, deterministic)
    let nf = fills.len();
    let mut parent: Vec<usize> = (0..nf).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let mut dir: HashMap<(u32, u32), usize> = HashMap::new();
    for (f, t) in fills.iter().enumerate() {
        for k in 0..3 {
            dir.insert((t[k], t[(k + 1) % 3]), f);
        }
    }
    for (f, t) in fills.iter().enumerate() {
        for k in 0..3 {
            if let Some(&g) = dir.get(&(t[(k + 1) % 3], t[k])) {
                let (ra, rb) = (find(&mut parent, f), find(&mut parent, g));
                if ra != rb {
                    parent[ra.max(rb)] = ra.min(rb);
                }
            }
        }
    }
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut gid: HashMap<usize, usize> = HashMap::new();
    for f in 0..nf {
        let r = find(&mut parent, f);
        let g = *gid.entry(r).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        groups[g].push(f);
    }
    st.patches = groups.len();
    let kl = (mode == FillMode::Fair && crease).then(|| KeptLocal::build(&faces[..first_fill], &fill_verts));
    let mut crease_set: HashSet<u32> = HashSet::new();
    // FYM-F1: kept faces near the fill for the pre-fairing pierce tests (crease plans, relaxation swaps)
    let near = NearKept::build(pos, &faces[..first_fill], &fills, &groups);
    let mut ctx = Ctx { pos, sigma, edges, near, pierce_refused: 0 };
    let mut out: Vec<[u32; 3]> = Vec::with_capacity(nf);
    let mut out_patch: Vec<usize> = Vec::with_capacity(nf);
    let mut left = max_new;
    if kl.is_some() {
        // FYM-H2m progress: the crease planning + piecewise sub-loop fills are a sub-stage of `fill` (only with
        // `fill: fair`); one tick per patch, the sub-loop DP checkpoints per diagonal length
        crate::progress::stage("fill.crease");
    }
    for (gi, g) in groups.iter().enumerate() {
        if kl.is_some() {
            crate::progress::tick(gi, groups.len());
        }
        let mut p = Patch { tris: Vec::new(), alive: Vec::new(), he: HashMap::new() };
        for &f in g {
            p.add(fills[f]);
        }
        let mut parts: Vec<Patch> = Vec::new();
        let plan = match kl.as_ref().map(|kl| crease_plan(&ctx, kl, &p)) {
            // FYM-F1 (review LA2-1): the piecewise fill (restored crease lines / corner + sub-loop fills) must not cross
            // more kept faces than the one-piece fill the seal pierce-checked; else that one-piece fill is kept
            Some(Ok(plan)) if plan_pierces(&ctx, &p, &plan) => {
                *st.crease_declined.entry("pierced".to_string()).or_default() += 1;
                None
            }
            Some(Ok(plan)) => Some(plan),
            Some(Err(Some(why))) => {
                *st.crease_declined.entry(why.to_string()).or_default() += 1;
                None
            }
            _ => None,
        };
        if let Some(plan) = plan {
            for k in &plan.old_inner {
                ctx.edges.remove(k);
            }
            for (x, s) in plan.new_pos.iter().zip(&plan.new_sigma) {
                let id = ctx.pos.len() as u32;
                ctx.pos.push(*x);
                ctx.sigma.insert(id, *s);
            }
            ctx.edges.extend(plan.new_edges.iter().copied());
            crease_set.extend(plan.crease.iter().copied());
            st.crease_patches += 1;
            st.crease_lines += plan.lines;
            st.crease_corners += plan.corners;
            st.crease_vertices += plan.new_pos.len();
            for sub in plan.subs {
                let mut sp = Patch { tris: Vec::new(), alive: Vec::new(), he: HashMap::new() };
                for t in sub {
                    sp.add(t);
                }
                parts.push(sp);
            }
        } else {
            parts.push(p);
        }
        for mut p in parts {
            let budget = left.min(crate::bounds::MAX_FILL_NEW_VERTS_PER_HOLE);
            let (a, s, capped) = refine_patch(&mut ctx, &mut p, budget);
            left -= a;
            st.refine_new_vertices += a;
            st.relax_swaps += s;
            st.capped_patches += usize::from(capped);
            let before = out.len();
            out.extend(p.tris.iter().zip(&p.alive).filter(|x| *x.1).map(|x| *x.0));
            out_patch.extend(std::iter::repeat_n(gi, out.len() - before));
        }
    }
    st.relax_pierce_refused = ctx.pierce_refused;
    faces.truncate(first_fill);
    faces.extend_from_slice(&out);
    st.fill_faces = out.len();
    // interior fill vertices: in a fill face, in no kept face
    // (crease vertices are held: they are boundary conditions of the sub-patches on both sides)
    let mut interior: Vec<u32> =
        out.iter().flatten().copied().filter(|v| !kept_nbrs.contains_key(v) && !crease_set.contains(v)).collect();
    interior.sort_unstable();
    interior.dedup();
    st.fill_vertices = interior.len() + st.crease_vertices;
    if mode == FillMode::Fair && !interior.is_empty() {
        // one-rings of interior vertices and of their neighbours (boundary vertices: kept + fill neighbours)
        let mut nbrs: HashMap<u32, Vec<u32>> = HashMap::new();
        for t in &out {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                nbrs.entry(a).or_default().push(b);
                nbrs.entry(b).or_default().push(a);
            }
        }
        for (v, l) in &kept_nbrs {
            if let Some(e) = nbrs.get_mut(v) {
                e.extend_from_slice(l);
            }
        }
        for l in nbrs.values_mut() {
            l.sort_unstable();
            l.dedup();
        }
        // FYM-H2: no umbrella row at a crease vertex (its ring spans both sides): each side is faired on its own
        for v in &crease_set {
            nbrs.remove(v);
        }
        let refined: Vec<V3> = interior.iter().map(|&v| ctx.pos[v as usize]).collect();
        let nrm = |pos: &[V3], t: &[u32; 3]| tri_normal_raw(pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
        // fold guard inputs: every edge of a fill face, with the face on the other side (fill face or the kept face
        // across a loop edge)
        let mut kept_he: HashMap<(u32, u32), usize> = HashMap::new();
        for (f, t) in faces[..first_fill].iter().enumerate() {
            for k in 0..3 {
                if fill_verts.contains(&t[k]) && fill_verts.contains(&t[(k + 1) % 3]) {
                    kept_he.insert((t[k], t[(k + 1) % 3]), f);
                }
            }
        }
        let mut fill_he: HashMap<(u32, u32), usize> = HashMap::new();
        for (f, t) in out.iter().enumerate() {
            for k in 0..3 {
                fill_he.insert((t[k], t[(k + 1) % 3]), f);
            }
        }
        // (patch, this fill face, other face: Ok(fill) / Err(kept)) per undirected edge seen from a fill face
        let mut pairs: Vec<(usize, usize, Result<usize, usize>)> = Vec::new();
        for (f, t) in out.iter().enumerate() {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                if let Some(&g) = fill_he.get(&(b, a)) {
                    if f < g {
                        pairs.push((out_patch[f], f, Ok(g)));
                    }
                } else if let Some(&g) = kept_he.get(&(b, a)) {
                    pairs.push((out_patch[f], f, Err(g)));
                }
            }
        }
        let folds = |pos: &[V3]| -> Vec<usize> {
            let mut c = vec![0usize; groups.len()];
            for &(gi, f, o) in &pairs {
                let n1 = normalize(nrm(pos, &out[f]));
                let n2 = normalize(match o {
                    Ok(g) => nrm(pos, &out[g]),
                    Err(g) => nrm(pos, &faces[g]),
                });
                // a fold: the two faces' normals more than 120 degrees apart (or a collapsed face)
                if dot(n1, n2) < -0.5 || norm(n1) == 0.0 {
                    c[gi] += 1;
                }
            }
            c
        };
        let folds_before = folds(ctx.pos);
        match fair_direct(ctx.pos, &interior, &nbrs) {
            Some(res) => {
                st.solver = "cholesky".into();
                st.cg_rel_residual = res;
            }
            None => {
                let (it, res) = fair(ctx.pos, &interior, &nbrs);
                st.solver = "cg".into();
                st.cg_iters = it;
                st.cg_rel_residual = res;
            }
        }
        st.faired_vertices = interior.len();
        // fold + pierce/self-intersection guard: a patch whose fairing added a fold (> 120 deg) or added a
        // non-adjacent triangle-triangle intersection (against kept faces or fill faces) reverts to refined positions
        let folds_after = folds(ctx.pos);
        let mut bad: Vec<bool> = (0..groups.len()).map(|g| folds_after[g] > folds_before[g]).collect();
        let back: HashMap<u32, V3> = interior.iter().copied().zip(refined).collect();
        revert_piercing_patches(ctx.pos, &faces[..first_fill], &out, &out_patch, groups.len(), &back, &mut bad);
        if bad.iter().any(|x| *x) {
            let mut reverted: HashSet<u32> = HashSet::new();
            for (f, t) in out.iter().enumerate() {
                if bad[out_patch[f]] {
                    for &v in t {
                        if let Some(&p0) = back.get(&v) {
                            ctx.pos[v as usize] = p0;
                            reverted.insert(v);
                        }
                    }
                }
            }
            st.fair_reverted_patches = bad.iter().filter(|x| **x).count();
            st.faired_vertices -= reverted.len();
        }
    }
    st
}

/// Collinear slit zip (Borodin et al. 2002 vertex-edge contraction, no vertex moves). `q` is a hole loop in FILL
/// orientation (the fill face over q[i] -> q[i+1] would use that direction; the kept face across it has
/// q[i+1] -> q[i]). When every loop vertex lies within `tol_rel` x the loop's length of the line through its two
/// farthest vertices u, w, and u, w are loop neighbours (the long edge), the kept face (w, u, x) across the long edge
/// is replaced by the fan (w, c1, x), (c1, c2, x), .., (ck, u, x) over the chain w -> c1 .. ck -> u. Returns the
/// replacement: (index of the kept face in `faces`, new faces), or None when the loop is not such a slit.
pub fn zip_slit(pos: &[V3], faces: &[[u32; 3]], face_of: &dyn Fn(u32, u32) -> Option<usize>, q: &[u32], tol_rel: f64) -> Option<(usize, Vec<[u32; 3]>)> {
    let n = q.len();
    if n < 3 {
        return None;
    }
    let len: f64 = (0..n).map(|i| dist(pos[q[i] as usize], pos[q[(i + 1) % n] as usize])).sum();
    if !(len > 0.0 && len.is_finite()) {
        return None;
    }
    // the long edge: the loop edge (q[i], q[i+1]) of greatest length
    let i = (0..n).max_by(|&a, &b| {
        let la = dist(pos[q[a] as usize], pos[q[(a + 1) % n] as usize]);
        let lb = dist(pos[q[b] as usize], pos[q[(b + 1) % n] as usize]);
        la.total_cmp(&lb).then(b.cmp(&a))
    })?;
    let (u, w) = (q[i], q[(i + 1) % n]);
    let (pu, pw) = (pos[u as usize], pos[w as usize]);
    let dir = sub(pu, pw);
    let l2 = norm2(dir);
    if !(l2 > 0.0 && l2.is_finite()) {
        return None;
    }
    // chain w -> c1 .. ck -> u (the loop after the long edge); collinear, strictly inside the edge, monotone
    let chain: Vec<u32> = (2..n + 1).map(|k| q[(i + k) % n]).collect(); // ends with u
    let mut last_t = 0.0;
    for &c in &chain[..chain.len() - 1] {
        let d = sub(pos[c as usize], pw);
        let t = dot(d, dir) / l2;
        let off = norm(sub(d, scale(dir, t)));
        // written so that a NaN offset / parameter is refused (NaN compares false)
        if !(off <= tol_rel * len && t > last_t && t < 1.0) {
            return None;
        }
        last_t = t;
    }
    if chain.len() < 2 {
        return None;
    }
    // the kept face holding w -> u (fill orientation u -> w)
    let f = face_of(w, u)?;
    let t = faces[f];
    let x = opp(&t, w, u);
    if x == w || x == u || chain.contains(&x) {
        return None;
    }
    let mut out = Vec::with_capacity(chain.len());
    let mut prev = w;
    for &c in &chain {
        out.push([prev, c, x]);
        prev = c;
    }
    // every new face must be non-degenerate and face the same way as the replaced one
    let n_old = tri_normal_raw(pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
    for nt in &out {
        let nn = tri_normal_raw(pos[nt[0] as usize], pos[nt[1] as usize], pos[nt[2] as usize]);
        if !(norm(nn) >= 1e-300 && dot(nn, n_old) > 0.0) {
            return None;
        }
    }
    Some((f, out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edges::EdgeTable;

    /// A UV sphere (closed) as positions + faces.
    pub(crate) fn sphere(nu: usize, nv: usize) -> (Vec<V3>, Vec<[u32; 3]>) {
        let mut pos = vec![[0.0, 0.0, 1.0]];
        for i in 1..nv {
            let th = std::f64::consts::PI * i as f64 / nv as f64;
            for j in 0..nu {
                let ph = 2.0 * std::f64::consts::PI * j as f64 / nu as f64;
                pos.push([th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()]);
            }
        }
        pos.push([0.0, 0.0, -1.0]);
        let s = (pos.len() - 1) as u32;
        let r = |i: usize, j: usize| (1 + (i - 1) * nu + j % nu) as u32;
        let mut f = Vec::new();
        for j in 0..nu {
            f.push([0, r(1, j), r(1, j + 1)]);
        }
        for i in 1..nv - 1 {
            for j in 0..nu {
                f.push([r(i, j), r(i + 1, j), r(i + 1, j + 1)]);
                f.push([r(i, j), r(i + 1, j + 1), r(i, j + 1)]);
            }
        }
        for j in 0..nu {
            f.push([s, r(nv - 1, j + 1), r(nv - 1, j)]);
        }
        (pos, f)
    }

    /// Cut the cap z > zc off the sphere and fan-fill the hole the way a minimal fill would: Liepa-like flat fan
    /// from the first loop vertex (only for the test: the fill is planar, slivers on purpose).
    fn sphere_with_flat_cap(zc: f64) -> (Vec<V3>, Vec<[u32; 3]>, usize) {
        let (pos, f) = sphere(32, 16);
        let keep: Vec<[u32; 3]> = f.iter().copied().filter(|t| t.iter().any(|&v| pos[v as usize][2] <= zc)).collect();
        let nk = keep.len();
        let loops = crate::clean::trace_loops(&keep, &vec![true; nk]);
        assert_eq!(loops.len(), 1);
        let q: Vec<u32> = loops[0].iter().rev().copied().collect();
        let mut faces = keep;
        for k in 1..q.len() - 1 {
            faces.push([q[0], q[k], q[k + 1]]);
        }
        (pos, faces, nk)
    }

    fn closed_manifold(faces: &[[u32; 3]]) -> bool {
        let et = EdgeTable::build(faces);
        (0..et.len()).all(|e| et.incidences(e).len() == 2)
    }

    fn cap_quality(pos: &[V3], faces: &[[u32; 3]], nk: usize) -> (f64, f64) {
        // (min angle deg, edge-length CV) over the fill faces
        let mut lens = Vec::new();
        let mut amin = 180.0f64;
        for t in &faces[nk..] {
            let p = [pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]];
            for k in 0..3 {
                let (a, b, c) = (p[k], p[(k + 1) % 3], p[(k + 2) % 3]);
                lens.push(dist(a, b));
                let ang = dot(normalize(sub(b, a)), normalize(sub(c, a))).clamp(-1.0, 1.0).acos().to_degrees();
                amin = amin.min(ang);
            }
        }
        let m = lens.iter().sum::<f64>() / lens.len() as f64;
        let sd = (lens.iter().map(|l| (l - m) * (l - m)).sum::<f64>() / lens.len() as f64).sqrt();
        (amin, sd / m)
    }

    #[test]
    fn first_fill_past_the_face_count_is_a_no_op() {
        let (mut pos, mut faces, nk) = sphere_with_flat_cap(0.5);
        let (p0, f0) = (pos.clone(), faces.clone());
        let past = faces.len() + 5;
        let st = refine_fair(&mut pos, &mut faces, past, FillMode::Refine, usize::MAX);
        assert_eq!((pos, faces), (p0, f0));
        assert_eq!(st.fill_faces_in, 0);
        assert_eq!(st.fill_faces, 0);
        assert!(nk < past);
    }

    #[test]
    fn minimal_is_a_no_op() {
        let (mut pos, mut faces, nk) = sphere_with_flat_cap(0.5);
        let (p0, f0) = (pos.clone(), faces.clone());
        let st = refine_fair(&mut pos, &mut faces, nk, FillMode::Minimal, usize::MAX);
        assert_eq!((pos, faces), (p0, f0));
        assert_eq!(st.refine_new_vertices, 0);
    }

    #[test]
    fn refine_matches_the_boundary_density_and_keeps_the_mesh_closed() {
        let (mut pos, mut faces, nk) = sphere_with_flat_cap(0.5);
        let q0 = cap_quality(&pos, &faces, nk);
        let n0 = pos.len();
        let st = refine_fair(&mut pos, &mut faces, nk, FillMode::Refine, usize::MAX);
        assert!(closed_manifold(&faces), "{st:?}");
        assert!(st.refine_new_vertices > 5, "{st:?}");
        assert_eq!(pos.len(), n0 + st.refine_new_vertices);
        let q1 = cap_quality(&pos, &faces, nk);
        // refinement: no sliver fan any more (min angle up, edge-length spread down)
        assert!(q1.0 > q0.0 + 5.0 && q1.1 < q0.1, "before {q0:?} after {q1:?} {st:?}");
        // refine alone keeps the new vertices on the flat cap plane
        let zc = pos[faces[nk][0] as usize][2];
        assert!(pos[n0..].iter().all(|p| (p[2] - zc).abs() < 1e-9));
        // fill mean edge length close to the boundary density (within a factor sqrt 2 either way)
        let sig: f64 = {
            let l: Vec<f64> = faces[..nk].iter().flat_map(|t| (0..3).map(move |k| (t[k], t[(k + 1) % 3]))).map(|(a, b)| dist(pos[a as usize], pos[b as usize])).collect();
            l.iter().sum::<f64>() / l.len() as f64
        };
        let fl: Vec<f64> = faces[nk..].iter().flat_map(|t| (0..3).map(move |k| (t[k], t[(k + 1) % 3]))).map(|(a, b)| dist(pos[a as usize], pos[b as usize])).collect();
        let fm = fl.iter().sum::<f64>() / fl.len() as f64;
        assert!(fm < 2.0 * sig && fm > 0.5 * sig, "fill mean edge {fm} vs surrounding {sig}");
    }

    #[test]
    fn fair_lifts_the_cap_toward_the_sphere() {
        let (pos0, faces0, nk) = sphere_with_flat_cap(0.5);
        let dev = |pos: &[V3], n0: usize| -> f64 {
            // mean | |p| - 1 | over the new interior vertices (true surface = unit sphere)
            let d: Vec<f64> = pos[n0..].iter().map(|p| (norm(*p) - 1.0).abs()).collect();
            d.iter().sum::<f64>() / d.len().max(1) as f64
        };
        let n0 = pos0.len();
        let (mut pr, mut fr) = (pos0.clone(), faces0.clone());
        refine_fair(&mut pr, &mut fr, nk, FillMode::Refine, usize::MAX);
        let (mut pf, mut ff) = (pos0.clone(), faces0.clone());
        let st = refine_fair(&mut pf, &mut ff, nk, FillMode::Fair, usize::MAX);
        assert!(closed_manifold(&ff));
        assert_eq!(fr, ff, "fairing moves vertices, not connectivity");
        assert!(st.faired_vertices > 0 && st.cg_rel_residual < 1e-6, "{st:?}");
        let (dr, df) = (dev(&pr, n0), dev(&pf, n0));
        assert!(df < 0.5 * dr, "refine {dr} fair {df}");
        // the faired cap bulges outward (z above the cut plane)
        assert!(pf[n0..].iter().all(|p| p[2] > 0.5 - 1e-9));
    }

    #[test]
    fn fair_keeps_a_cap_larger_than_a_hemisphere() {
        // the loop sits below the equator: near it the true surface (and the faired cap) faces > 90 degrees away
        // from the flat fill. That is not a fold; the patch must stay faired.
        let (mut pos, mut faces, nk) = sphere_with_flat_cap(-0.3);
        let n0 = pos.len();
        let st = refine_fair(&mut pos, &mut faces, nk, FillMode::Fair, usize::MAX);
        assert!(closed_manifold(&faces));
        assert_eq!(st.fair_reverted_patches, 0, "{st:?}");
        assert!(st.faired_vertices > 10, "{st:?}");
        // the faired cap bulges well above the cut plane z = -0.3 towards the removed top (measured: 0.18; the uniform
        // bi-Laplacian membrane is flatter than the sphere, so the bound is not the sphere's 1.0)
        let top = pos[n0..].iter().map(|p| p[2]).fold(f64::MIN, f64::max);
        assert!(top > 0.1, "top {top}");
    }

    #[test]
    fn refine_is_deterministic_and_bounded() {
        let (pos0, faces0, nk) = sphere_with_flat_cap(0.3);
        let (mut a, mut fa) = (pos0.clone(), faces0.clone());
        let (mut b, mut fb) = (pos0.clone(), faces0.clone());
        let sa = refine_fair(&mut a, &mut fa, nk, FillMode::Fair, usize::MAX);
        let sb = refine_fair(&mut b, &mut fb, nk, FillMode::Fair, usize::MAX);
        assert_eq!((a.len(), &fa), (b.len(), &fb));
        assert!(a.iter().zip(&b).all(|(x, y)| x == y));
        assert_eq!(sa, sb);
        let (mut c, mut fc) = (pos0.clone(), faces0.clone());
        let sc = refine_fair(&mut c, &mut fc, nk, FillMode::Refine, 3);
        assert_eq!(sc.refine_new_vertices, 3);
        assert_eq!(sc.capped_patches, 1);
        assert!(closed_manifold(&fc));
    }

    #[test]
    fn collinear_slit_is_zipped_by_splitting_the_long_edge() {
        // two triangles (0,1,2) and (1,0,3) sharing edge 0-1; vertex 4 on edge 0-1 makes the slit loop
        // 0 -> 4 -> 1 (fill orientation 1 -> 0 ... ) after the stitch triangle (0, 4, 1) was dropped as degenerate
        let pos = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [0.5, 0.0, 0.0]];
        // upper side split at 4: (0,4,2), (4,1,2); lower side still the long edge: (1,0,3)
        let faces = vec![[0u32, 4, 2], [4, 1, 2], [1, 0, 3]];
        // the slit loop in fill orientation: 0 -> 1 is the long fill edge (kept face (1, 0, 3) has 1 -> 0), chain
        // 1 -> 4 -> 0 (the kept faces have 4 -> 1 and 0 -> 4)
        let q = vec![0u32, 1, 4];
        let face_of = |a: u32, b: u32| faces.iter().position(|t| (0..3).any(|k| t[k] == a && t[(k + 1) % 3] == b));
        let (f, new) = zip_slit(&pos, &faces, &face_of, &q, 1e-9).expect("collinear slit");
        assert_eq!(f, 2);
        assert_eq!(new, vec![[1, 4, 3], [4, 0, 3]]);
        let mut out = faces.clone();
        out.remove(f);
        out.extend(new);
        // edge 0-4 and 4-1 now have two faces each; no edge has more than two
        let et = EdgeTable::build(&out);
        assert!((0..et.len()).all(|e| et.incidences(e).len() <= 2));
        let interior = (0..et.len()).filter(|&e| et.incidences(e).len() == 2).count();
        assert_eq!(interior, 4); // 0-4, 4-1, 4-2, 4-3
        // a loop that is not collinear is not a slit
        let pos2 = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [0.5, 0.3, 0.0]];
        assert!(zip_slit(&pos2, &faces, &face_of, &q, 1e-9).is_none());
    }

    #[test]
    fn slit_zip_refuses_non_finite_loop_positions() {
        // same slit as above, but the chain vertex 4 has a NaN / infinite coordinate: every comparison with NaN is
        // false, so the collinearity / monotone / orientation guards used to pass and a NaN fan was returned
        let faces = vec![[0u32, 4, 2], [4, 1, 2], [1, 0, 3]];
        let q = vec![0u32, 1, 4];
        let face_of = |a: u32, b: u32| faces.iter().position(|t| (0..3).any(|k| t[k] == a && t[(k + 1) % 3] == b));
        for bad in [f64::NAN, f64::INFINITY] {
            let pos = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [bad, 0.0, 0.0]];
            assert!(zip_slit(&pos, &faces, &face_of, &q, 1e-9).is_none(), "non-finite {bad} must not zip");
        }
    }

    #[test]
    fn h1v_fair_reverts_patch_that_pierces_thin_opposite_wall() {
        // D2 regression: countersunk hole on top of a thin two-walled slab (bottom wall at z = 0.0135, hole loop at
        // z >= 0.014). Flat refined fill sits above the bottom wall with 0 intersections; unguarded U^2 = 0 fairing
        // pushes the patch down to z ~ 0.003 through the opposite wall and must be reverted.
        let gn = 24usize;
        let xs: Vec<f64> = (0..=gn).map(|i| -1.0 + 2.0 * i as f64 / gn as f64).collect();
        let top_z = |x: f64, y: f64| -> f64 {
            let r = x.hypot(y);
            if r >= 0.55 {
                0.04
            } else {
                let t = ((0.55 - r) / (0.55 - 0.25)).max(0.0);
                0.04 - 0.026 * t.powf(1.3)
            }
        };
        let z_bot = 0.0135;
        let mut vmap: HashMap<(u8, usize, usize), u32> = HashMap::new();
        let mut pos: Vec<V3> = Vec::new();
        let mut vid = |tag: u8, ix: usize, iy: usize, p: V3| -> u32 {
            *vmap.entry((tag, ix, iy)).or_insert_with(|| {
                let id = pos.len() as u32;
                pos.push(p);
                id
            })
        };
        let mut faces: Vec<[u32; 3]> = Vec::new();
        let (h_lo, h_hi) = (9usize, 15usize); // x, y in [-0.25, 0.25]
        for ix in 0..gn {
            for iy in 0..gn {
                let b00 = vid(0, ix, iy, [xs[ix], xs[iy], z_bot]);
                let b10 = vid(0, ix + 1, iy, [xs[ix + 1], xs[iy], z_bot]);
                let b11 = vid(0, ix + 1, iy + 1, [xs[ix + 1], xs[iy + 1], z_bot]);
                let b01 = vid(0, ix, iy + 1, [xs[ix], xs[iy + 1], z_bot]);
                faces.push([b00, b11, b10]);
                faces.push([b00, b01, b11]);
                if !((h_lo..h_hi).contains(&ix) && (h_lo..h_hi).contains(&iy)) {
                    let t00 = vid(1, ix, iy, [xs[ix], xs[iy], top_z(xs[ix], xs[iy])]);
                    let t10 = vid(1, ix + 1, iy, [xs[ix + 1], xs[iy], top_z(xs[ix + 1], xs[iy])]);
                    let t11 = vid(1, ix + 1, iy + 1, [xs[ix + 1], xs[iy + 1], top_z(xs[ix + 1], xs[iy + 1])]);
                    let t01 = vid(1, ix, iy + 1, [xs[ix], xs[iy + 1], top_z(xs[ix], xs[iy + 1])]);
                    faces.push([t00, t10, t11]);
                    faces.push([t00, t11, t01]);
                }
            }
        }
        for i in 0..gn {
            let (b0, b1) = (vid(0, i, 0, [xs[i], -1.0, z_bot]), vid(0, i + 1, 0, [xs[i + 1], -1.0, z_bot]));
            let (t0, t1) = (vid(1, i, 0, [xs[i], -1.0, 0.04]), vid(1, i + 1, 0, [xs[i + 1], -1.0, 0.04]));
            faces.extend([[b0, b1, t1], [b0, t1, t0]]);
            let (b0, b1) = (vid(0, i, gn, [xs[i], 1.0, z_bot]), vid(0, i + 1, gn, [xs[i + 1], 1.0, z_bot]));
            let (t0, t1) = (vid(1, i, gn, [xs[i], 1.0, 0.04]), vid(1, i + 1, gn, [xs[i + 1], 1.0, 0.04]));
            faces.extend([[b0, t1, b1], [b0, t0, t1]]);
            let (b0, b1) = (vid(0, 0, i, [-1.0, xs[i], z_bot]), vid(0, 0, i + 1, [-1.0, xs[i + 1], z_bot]));
            let (t0, t1) = (vid(1, 0, i, [-1.0, xs[i], 0.04]), vid(1, 0, i + 1, [-1.0, xs[i + 1], 0.04]));
            faces.extend([[b0, t1, b1], [b0, t0, t1]]);
            let (b0, b1) = (vid(0, gn, i, [1.0, xs[i], z_bot]), vid(0, gn, i + 1, [1.0, xs[i + 1], z_bot]));
            let (t0, t1) = (vid(1, gn, i, [1.0, xs[i], 0.04]), vid(1, gn, i + 1, [1.0, xs[i + 1], 0.04]));
            faces.extend([[b0, b1, t1], [b0, t1, t0]]);
        }
        let nk = faces.len();
        let loops = crate::clean::trace_loops(&faces, &vec![true; nk]);
        assert_eq!(loops.len(), 1);
        let q: Vec<u32> = loops[0].iter().rev().copied().collect();
        for k in 1..q.len() - 1 {
            faces.push([q[0], q[k], q[k + 1]]);
        }
        let st = refine_fair(&mut pos, &mut faces, nk, FillMode::Fair, usize::MAX);
        assert!(closed_manifold(&faces), "{st:?}");
        assert_eq!(st.fair_reverted_patches, 1, "thin-wall pierce must revert patch: {st:?}");
        assert_eq!(st.faired_vertices, 0, "{st:?}");
        let min_z = pos.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min);
        assert!(min_z >= z_bot - 1e-12, "faired patch pierced opposite wall: min_z={min_z} < {z_bot}");
    }

    #[test]
    fn h1v_fold_guard_reverts_patch_when_fairing_adds_a_fold() {
        // Pins the > 120-deg fold guard directly on a coplanar z = 0 annulus with a strong asymmetric radial pull on +x
        // (zero 3D triangle-triangle intersections because all top + fill faces share z = 0, so only the fold guard can
        // catch the inverted fill faces).
        let n = 24usize;
        let mut pos: Vec<V3> = Vec::new();
        for i in 0..n {
            let th = std::f64::consts::TAU * i as f64 / n as f64;
            pos.push([th.cos(), th.sin(), 0.0]);
        }
        for i in 0..n {
            let th = std::f64::consts::TAU * i as f64 / n as f64;
            let r_out = if th.cos() > 0.75 { 12.0 } else { 1.25 };
            pos.push([r_out * th.cos(), r_out * th.sin(), 0.0]);
        }
        let bot = pos.len() as u32;
        pos.push([0.0, 0.0, -3.0]);
        let mut faces: Vec<[u32; 3]> = Vec::new();
        for i in 0..n {
            let (i0, i1) = (i as u32, ((i + 1) % n) as u32);
            let (o0, o1) = ((n + i) as u32, (n + (i + 1) % n) as u32);
            faces.push([i1, i0, o0]);
            faces.push([i1, o0, o1]);
            faces.push([o0, o1, bot]);
        }
        let nk = faces.len();
        let pivot = 12u32;
        for k in 1..n as u32 - 1 {
            faces.push([pivot, (pivot + k) % n as u32, (pivot + k + 1) % n as u32]);
        }
        let st = refine_fair(&mut pos, &mut faces, nk, FillMode::Fair, usize::MAX);
        assert!(closed_manifold(&faces), "{st:?}");
        assert!(st.refine_new_vertices > 0, "{st:?}");
        assert_eq!(st.fair_reverted_patches, 1, "asymmetric coplanar fold must revert patch: {st:?}");
        assert_eq!(st.faired_vertices, 0, "{st:?}");
        for t in &faces[nk..] {
            let nz = tri_normal_raw(pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize])[2];
            assert!(nz > 0.0, "reverted fill face must not stay inverted: nz={nz}");
        }
    }

    // ---------------------------------------------------------------------------------------------- FYM-H2 fixtures

    /// Weld helper: one vertex per lattice key.
    struct Lat {
        pos: Vec<V3>,
        id: HashMap<(i64, i64, i64), u32>,
    }
    impl Lat {
        fn v(&mut self, k: (i64, i64, i64), p: V3) -> u32 {
            let n = self.pos.len() as u32;
            *self.id.entry(k).or_insert_with(|| {
                self.pos.push(p);
                n
            })
        }
    }

    /// An open sheet over (x, y) in [-1, 1]^2 (2n x 2n quads) folded along the y axis: x <= 0 stays in z = 0, x >= 0
    /// is turned by `phi` about the y axis ((x, y) -> (x cos phi, y, x sin phi)): a straight crease of dihedral `phi`
    /// (phi > 0: a valley, the faces' normals turn towards each other; phi < 0: a ridge).
    fn folded_sheet(n: usize, phi: f64) -> (Vec<V3>, Vec<[u32; 3]>) {
        let mut l = Lat { pos: Vec::new(), id: HashMap::new() };
        let h = 1.0 / n as f64;
        let n = n as i64;
        let mut f = Vec::new();
        let v = |l: &mut Lat, i: i64, j: i64| {
            let (x, y) = (i as f64 * h, j as f64 * h);
            let p = if x <= 0.0 { [x, y, 0.0] } else { [x * phi.cos(), y, x * phi.sin()] };
            l.v((i, j, 0), p)
        };
        for i in -n..n {
            for j in -n..n {
                let (a, b, c, d) = (v(&mut l, i, j), v(&mut l, i + 1, j), v(&mut l, i + 1, j + 1), v(&mut l, i, j + 1));
                f.push([a, b, c]);
                f.push([a, c, d]);
            }
        }
        (l.pos, f)
    }

    /// The closed unit cube [0, 1]^3, n x n quads per side, outward faces.
    fn cube_grid(n: usize) -> (Vec<V3>, Vec<[u32; 3]>) {
        let mut l = Lat { pos: Vec::new(), id: HashMap::new() };
        let n = n as i64;
        let h = 1.0 / n as f64;
        let mut f = Vec::new();
        // per side: (fixed axis, fixed value 0 or n, u axis, v axis) with u x v = outward normal
        let sides = [(0usize, n, 1usize, 2usize), (0, 0, 2, 1), (1, n, 2, 0), (1, 0, 0, 2), (2, n, 0, 1), (2, 0, 1, 0)];
        for &(ax, val, ua, va) in &sides {
            for i in 0..n {
                for j in 0..n {
                    let mut ids = [0u32; 4];
                    for (k, (di, dj)) in [(0, 0), (1, 0), (1, 1), (0, 1)].into_iter().enumerate() {
                        let mut c = [0i64; 3];
                        c[ax] = val;
                        c[ua] = i + di;
                        c[va] = j + dj;
                        ids[k] = l.v((c[0], c[1], c[2]), [c[0] as f64 * h, c[1] as f64 * h, c[2] as f64 * h]);
                    }
                    f.push([ids[0], ids[1], ids[2]]);
                    f.push([ids[0], ids[2], ids[3]]);
                }
            }
        }
        (l.pos, f)
    }

    /// A closed cylinder (radius 1, z in [0, 1]): nu segments, nz side rows, nr rings on each cap. The top rim is a
    /// curved 90-degree crease.
    fn cylinder(nu: usize, nz: usize, nr: usize) -> (Vec<V3>, Vec<[u32; 3]>) {
        let mut l = Lat { pos: Vec::new(), id: HashMap::new() };
        let mut f = Vec::new();
        let ang = |j: usize| std::f64::consts::TAU * (j % nu) as f64 / nu as f64;
        // side vertex (row k, segment j); cap vertex (cap 0 / 1, ring r, segment j), ring nr = the rim (side row)
        let side = |l: &mut Lat, k: usize, j: usize| {
            let a = ang(j);
            l.v((0, k as i64, (j % nu) as i64), [a.cos(), a.sin(), k as f64 / nz as f64])
        };
        for k in 0..nz {
            for j in 0..nu {
                let (a, b, c, d) = (side(&mut l, k, j), side(&mut l, k, j + 1), side(&mut l, k + 1, j + 1), side(&mut l, k + 1, j));
                f.push([a, b, c]);
                f.push([a, c, d]);
            }
        }
        for cap in 0..2usize {
            let z = cap as f64;
            let row = if cap == 1 { nz } else { 0 };
            let centre = l.v((1 + cap as i64, 0, 0), [0.0, 0.0, z]);
            let ring = |l: &mut Lat, r: usize, j: usize| -> u32 {
                if r == nr {
                    side(l, row, j)
                } else {
                    let (a, rr) = (ang(j), r as f64 / nr as f64);
                    l.v((1 + cap as i64, r as i64, (j % nu) as i64), [rr * a.cos(), rr * a.sin(), z])
                }
            };
            for j in 0..nu {
                let (a, b) = (ring(&mut l, 1, j), ring(&mut l, 1, j + 1));
                f.push(if cap == 1 { [centre, a, b] } else { [centre, b, a] });
            }
            for r in 1..nr {
                for j in 0..nu {
                    let (a, b, c, d) = (ring(&mut l, r, j), ring(&mut l, r, j + 1), ring(&mut l, r + 1, j + 1), ring(&mut l, r + 1, j));
                    if cap == 1 {
                        f.push([a, d, c]);
                        f.push([a, c, b]);
                    } else {
                        f.push([a, b, c]);
                        f.push([a, c, d]);
                    }
                }
            }
        }
        (l.pos, f)
    }

    /// Cut the faces whose centroid lies within `r` of `c` and close the hole the way the seal's fallback does: a fan
    /// around the loop's centroid (one new vertex). Returns (positions, faces, number of kept faces).
    fn cut_and_fan(pos: Vec<V3>, f: Vec<[u32; 3]>, c: V3, r: f64) -> (Vec<V3>, Vec<[u32; 3]>, usize) {
        cut_and_fan_by(pos, f, c, r, &|_| false)
    }

    /// [`cut_and_fan`], also removing every face whose centroid satisfies `extra`.
    fn cut_and_fan_by(mut pos: Vec<V3>, f: Vec<[u32; 3]>, c: V3, r: f64, extra: &dyn Fn(V3) -> bool) -> (Vec<V3>, Vec<[u32; 3]>, usize) {
        let cen = |t: &[u32; 3]| scale(add(add(pos[t[0] as usize], pos[t[1] as usize]), pos[t[2] as usize]), 1.0 / 3.0);
        let keep: Vec<[u32; 3]> = f.iter().copied().filter(|t| dist(cen(t), c) > r && !extra(cen(t))).collect();
        let nk = keep.len();
        // the hole loop = the boundary loop nearest to c
        let loops = crate::clean::trace_loops(&keep, &vec![true; nk]);
        let near = |l: &Vec<u32>| l.iter().map(|&v| dist(pos[v as usize], c)).fold(0.0f64, f64::max);
        let hole = loops.iter().min_by(|a, b| near(a).total_cmp(&near(b))).expect("a hole");
        assert!(near(hole) < 2.0 * r, "hole loop near the cut");
        let q: Vec<u32> = hole.iter().rev().copied().collect();
        let m = scale(q.iter().fold([0.0; 3], |a, &v| add(a, pos[v as usize])), 1.0 / q.len() as f64);
        let cid = pos.len() as u32;
        pos.push(m);
        let mut faces = keep;
        for k in 0..q.len() {
            faces.push([q[k], q[(k + 1) % q.len()], cid]);
        }
        (pos, faces, nk)
    }

    fn d_sheet(p: V3, phi: f64) -> f64 {
        let da = if p[0] <= 0.0 { p[2].abs() } else { p[0].hypot(p[2]) };
        let (u, w) = (p[0] * phi.cos() + p[2] * phi.sin(), -p[0] * phi.sin() + p[2] * phi.cos());
        let db = if u >= 0.0 { w.abs() } else { u.hypot(w) };
        da.min(db)
    }

    fn d_cube(p: V3) -> f64 {
        let inside = p.iter().all(|&x| (0.0..=1.0).contains(&x));
        if inside {
            p.iter().map(|&x| x.min(1.0 - x)).fold(f64::INFINITY, f64::min)
        } else {
            norm(sub(p, p.map(|x| x.clamp(0.0, 1.0))))
        }
    }

    fn d_cylinder(p: V3) -> f64 {
        let rho = p[0].hypot(p[1]);
        let dz = if p[2] < 0.0 { -p[2] } else if p[2] > 1.0 { p[2] - 1.0 } else { 0.0 };
        let side = (rho - 1.0).hypot(dz);
        let dr = (rho - 1.0).max(0.0);
        side.min(dr.hypot(p[2] - 1.0)).min(dr.hypot(p[2]))
    }

    /// (mean, max) distance of the fill vertices (in a fill face, in no kept face) to the reference surface.
    fn fill_dev(pos: &[V3], faces: &[[u32; 3]], nk: usize, d: &dyn Fn(V3) -> f64) -> (f64, f64) {
        let kept: HashSet<u32> = faces[..nk].iter().flatten().copied().collect();
        let mut vs: Vec<u32> = faces[nk..].iter().flatten().copied().filter(|v| !kept.contains(v)).collect();
        vs.sort_unstable();
        vs.dedup();
        let ds: Vec<f64> = vs.iter().map(|&v| d(pos[v as usize])).collect();
        (ds.iter().sum::<f64>() / ds.len().max(1) as f64, ds.iter().copied().fold(0.0, f64::max))
    }

    /// Largest dihedral angle (degrees) over the edges that touch a fill face: the sharpness the fill keeps.
    fn fill_max_dihedral(pos: &[V3], faces: &[[u32; 3]], nk: usize) -> f64 {
        let mut he: HashMap<(u32, u32), usize> = HashMap::new();
        for (f, t) in faces.iter().enumerate() {
            for k in 0..3 {
                he.insert((t[k], t[(k + 1) % 3]), f);
            }
        }
        let nrm = |t: &[u32; 3]| normalize(tri_normal_raw(pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]));
        let mut best = 0.0f64;
        for t in &faces[nk..] {
            for k in 0..3 {
                if let Some(&g) = he.get(&(t[(k + 1) % 3], t[k])) {
                    best = best.max(dot(nrm(t), nrm(&faces[g])).clamp(-1.0, 1.0).acos().to_degrees());
                }
            }
        }
        best
    }

    /// Boundary edges and non-manifold edges.
    fn open_edges(faces: &[[u32; 3]]) -> (usize, usize) {
        let et = EdgeTable::build(faces);
        let b = (0..et.len()).filter(|&e| et.incidences(e).len() == 1).count();
        let nm = (0..et.len()).filter(|&e| et.incidences(e).len() > 2).count();
        (b, nm)
    }

    /// Intersecting pairs (no shared vertex) between a fill face and any other face (brute force: small fixtures).
    fn fill_self_hits(pos: &[V3], faces: &[[u32; 3]], nk: usize) -> usize {
        let tri = |t: &[u32; 3]| [pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]];
        let mut c = 0;
        for (i, a) in faces.iter().enumerate().skip(nk) {
            for (j, b) in faces.iter().enumerate() {
                if (j >= nk && j <= i) || a.iter().any(|v| b.contains(v)) {
                    continue;
                }
                c += usize::from(tri_tri_hit(tri(a), tri(b)));
            }
        }
        c
    }

    struct H2Case {
        name: &'static str,
        pos: Vec<V3>,
        faces: Vec<[u32; 3]>,
        nk: usize,
        d: Box<dyn Fn(V3) -> f64>,
        /// the true dihedral along the crease the hole crosses
        crease_deg: f64,
    }

    fn h2_cases() -> Vec<H2Case> {
        let sheet = |name, phi_deg: f64| {
            let phi = phi_deg.to_radians();
            let (p, f) = folded_sheet(12, phi);
            let (pos, faces, nk) = cut_and_fan(p, f, [0.0, 0.0, 0.0], 0.42);
            H2Case { name, pos, faces, nk, d: Box::new(move |x: V3| d_sheet(x, phi)), crease_deg: phi_deg.abs() }
        };
        // the 90-degree valley again, but the strip of upturned faces next to the fold is cut a little further than
        // the disc: the hole loop runs ALONG the crease for two edges at each end before it turns away (as on coarse
        // CAD meshes)
        let (p, f) = folded_sheet(12, std::f64::consts::FRAC_PI_2);
        let h = 1.0 / 12.0;
        let strip = move |x: V3| x[0].abs() < 1e-9 && x[2] > 0.0 && x[2] < h && x[1].abs() < 0.42 + 2.0 * h;
        let (ap, af, ank) = cut_and_fan_by(p, f, [0.0, 0.0, 0.0], 0.42, &strip);
        let (p, f) = cube_grid(12);
        let (cp, cf, cnk) = cut_and_fan(p, f, [1.0, 1.0, 1.0], 0.36);
        let (p, f) = cube_grid(12);
        let (ep, ef, enk) = cut_and_fan(p, f, [0.5, 1.0, 1.0], 0.3);
        let (p, f) = cylinder(48, 8, 8);
        let (yp, yf, ynk) = cut_and_fan(p, f, [1.0, 0.0, 1.0], 0.33);
        vec![
            sheet("sheet_valley_90", 90.0),
            sheet("sheet_ridge_90", -90.0),
            sheet("sheet_valley_135", 45.0),
            H2Case {
                name: "sheet_valley_90_loop_along_crease",
                pos: ap,
                faces: af,
                nk: ank,
                d: Box::new(|x: V3| d_sheet(x, std::f64::consts::FRAC_PI_2)),
                crease_deg: 90.0,
            },
            H2Case { name: "cube_edge_90", pos: ep, faces: ef, nk: enk, d: Box::new(d_cube), crease_deg: 90.0 },
            H2Case { name: "cube_corner", pos: cp, faces: cf, nk: cnk, d: Box::new(d_cube), crease_deg: 90.0 },
            H2Case { name: "cylinder_rim", pos: yp, faces: yf, nk: ynk, d: Box::new(d_cylinder), crease_deg: 90.0 },
        ]
    }

    fn h2_run(c: &H2Case, mode: FillMode, crease: bool) -> (Vec<V3>, Vec<[u32; 3]>, FillStats) {
        let (mut pos, mut faces) = (c.pos.clone(), c.faces.clone());
        let st = refine_fair_opt(&mut pos, &mut faces, c.nk, mode, usize::MAX, crease);
        (pos, faces, st)
    }

    #[test]
    fn h2_fair_restores_a_straight_crease_across_the_hole_exactly() {
        // a 90-degree valley, a 90-degree ridge, a 135-degree fold and a cube edge: both sides are planes and the
        // crease is a line, so the piecewise fair fill lies ON the reference (the FYM-H1v fair rounds it)
        for c in h2_cases().iter().filter(|c| c.name.starts_with("sheet") || c.name == "cube_edge_90") {
            let open0 = open_edges(&c.faces);
            let (pos, faces, st) = h2_run(c, FillMode::Fair, true);
            assert_eq!(st.crease_lines, 1, "{}: {st:?}", c.name);
            assert_eq!(st.crease_corners, 0, "{}", c.name);
            assert_eq!(st.fair_reverted_patches, 0, "{}: {st:?}", c.name);
            assert_eq!(open_edges(&faces), open0, "{}: no new open / non-manifold edge", c.name);
            let (mean, max) = fill_dev(&pos, &faces, c.nk, &*c.d);
            assert!(max < 1e-9, "{}: fill off the reference: mean {mean:e} max {max:e}", c.name);
            let dh = fill_max_dihedral(&pos, &faces, c.nk);
            assert!((dh - c.crease_deg).abs() < 1.0, "{}: crease dihedral {dh} vs {}", c.name, c.crease_deg);
            assert_eq!(fill_self_hits(&pos, &faces, c.nk), 0, "{}", c.name);
            // the FYM-H1v fairing (no crease) rounds the same hole
            let (p0, f0, _) = h2_run(c, FillMode::Fair, false);
            let (_, max0) = fill_dev(&p0, &f0, c.nk, &*c.d);
            assert!(max0 > 1e-3, "{}: H1v fair already on the reference? {max0:e}", c.name);
        }
    }

    #[test]
    fn h2_fair_restores_a_cube_corner() {
        let c = h2_cases().into_iter().find(|c| c.name == "cube_corner").unwrap();
        let (pos, faces, st) = h2_run(&c, FillMode::Fair, true);
        assert_eq!((st.crease_lines, st.crease_corners), (0, 1), "{st:?}");
        assert!(closed_manifold(&faces), "{st:?}");
        let (mean, max) = fill_dev(&pos, &faces, c.nk, &*c.d);
        assert!(max < 1e-9, "corner fill off the cube: mean {mean:e} max {max:e}");
        // the corner vertex itself is restored
        assert!(pos.iter().any(|p| dist(*p, [1.0, 1.0, 1.0]) < 1e-9));
        assert_eq!(fill_self_hits(&pos, &faces, c.nk), 0);
    }

    #[test]
    fn h2_fair_keeps_a_curved_crease_on_a_cylinder_rim() {
        let c = h2_cases().into_iter().find(|c| c.name == "cylinder_rim").unwrap();
        let (pos, faces, st) = h2_run(&c, FillMode::Fair, true);
        assert_eq!(st.crease_lines, 1, "{st:?}");
        assert!(closed_manifold(&faces), "{st:?}");
        let (mean, max) = fill_dev(&pos, &faces, c.nk, &*c.d);
        let (p0, f0, _) = h2_run(&c, FillMode::Fair, false);
        let (mean0, max0) = fill_dev(&p0, &f0, c.nk, &*c.d);
        assert!(mean < 0.5 * mean0 && max < 0.7 * max0, "crease {mean:e}/{max:e} vs H1v fair {mean0:e}/{max0:e}");
        assert!(fill_max_dihedral(&pos, &faces, c.nk) > 70.0);
        assert_eq!(fill_self_hits(&pos, &faces, c.nk), 0);
    }

    #[test]
    fn h2_smooth_holes_are_untouched_by_the_crease_rule() {
        // no crease on the sphere: the fair fill is byte-identical with and without the crease rule
        for zc in [0.5, -0.3] {
            let (pos0, faces0, nk) = sphere_with_flat_cap(zc);
            let (mut a, mut fa) = (pos0.clone(), faces0.clone());
            let (mut b, mut fb) = (pos0.clone(), faces0.clone());
            let sa = refine_fair_opt(&mut a, &mut fa, nk, FillMode::Fair, usize::MAX, true);
            let sb = refine_fair_opt(&mut b, &mut fb, nk, FillMode::Fair, usize::MAX, false);
            assert_eq!((&a, &fa, &sa), (&b, &fb, &sb));
            assert_eq!(sa.crease_patches, 0);
        }
    }

    #[test]
    fn h2_refine_mode_ignores_creases() {
        // the crease rule is part of `fair` only: `refine` output is the same with and without it
        let c = h2_cases().into_iter().find(|c| c.name == "sheet_valley_90").unwrap();
        let (a, fa, sa) = h2_run(&c, FillMode::Refine, true);
        let (b, fb, sb) = h2_run(&c, FillMode::Refine, false);
        assert_eq!((a, fa, sa.crease_patches), (b, fb, sb.crease_patches));
    }

    #[test]
    fn h2_unpaired_crease_ends_do_not_pair() {
        // two ends whose directions do not meet along the chord stay unpaired (they end smoothly); a matching pair
        // pairs; a pair of opposite dihedral sign does not
        let pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let q: Vec<u32> = (0..6).collect();
        let along = [(1usize, [0.0, 1.0, 0.0], 90.0), (4usize, [0.0, -1.0, 0.0], 90.0)];
        assert_eq!(pair_creases(&pos, &q, &along), vec![(0, 1)]);
        let skew = [(1usize, [0.0, 1.0, 0.0], 90.0), (4usize, [1.0, 0.0, 0.0], 90.0)];
        assert!(pair_creases(&pos, &q, &skew).is_empty());
        let sign = [(1usize, [0.0, 1.0, 0.0], 90.0), (4usize, [0.0, -1.0, 0.0], -90.0)];
        assert!(pair_creases(&pos, &q, &sign).is_empty());
        let blunt = [(1usize, [0.0, 1.0, 0.0], 90.0), (4usize, [0.0, -1.0, 0.0], 45.0)];
        assert!(pair_creases(&pos, &q, &blunt).is_empty());
    }

    /// FYM-F1 (review LA2-1): the cube-corner hole with a thin kept wall just outside the corner (the plane
    /// x + y + z = 2.85, a separate kept triangle that crosses no kept cube face): the restored corner (x + y + z = 3)
    /// and the sub-loop fills around it cross the wall, the seal's one-piece fan (x + y + z <= 2.7) does not. The plan
    /// is declined as `pierced`, the fill keeps the one-piece patch and crosses nothing.
    #[test]
    fn f1_crease_plan_that_crosses_a_kept_wall_falls_back_to_the_one_piece_fill() {
        let c = h2_cases().into_iter().find(|c| c.name == "cube_corner").unwrap();
        let (mut pos, faces) = (c.pos.clone(), c.faces.clone());
        let w0 = pos.len() as u32;
        pos.extend([[1.05, 1.05, 0.75], [1.05, 0.75, 1.05], [0.75, 1.05, 1.05]]);
        let mut f: Vec<[u32; 3]> = faces[..c.nk].to_vec();
        f.push([w0, w0 + 1, w0 + 2]);
        f.extend_from_slice(&faces[c.nk..]);
        let nk = c.nk + 1;
        assert_eq!(fill_self_hits(&pos, &f, nk), 0, "the seal's fan crosses nothing");
        // without the wall the plan restores the corner (h2_fair_restores_a_cube_corner); the wall is in its way
        let (mut p1, mut f1) = (pos.clone(), f.clone());
        let st = refine_fair_opt(&mut p1, &mut f1, nk, FillMode::Fair, usize::MAX, true);
        assert_eq!(st.crease_declined.get("pierced"), Some(&1), "{st:?}");
        assert_eq!((st.crease_lines, st.crease_corners, st.crease_patches), (0, 0, 0), "{st:?}");
        assert_eq!(fill_self_hits(&p1, &f1, nk), 0, "the fill crosses the kept wall: {st:?}");
        assert!(closed_manifold(&f1[..c.nk].iter().chain(&f1[nk..]).copied().collect::<Vec<_>>()), "{st:?}");
    }

    /// FYM-F1 (review LA2-2): a relaxation swap of a non-planar quad lifts the surface from the low diagonal PQ
    /// (z = 0) to the high one RS (z = 0.2); a thin kept wall standing over the quad's centre (z in [0.1, 0.3]) is
    /// crossed by the two new triangles and by neither old one. Without the guard the swap is made (the defect);
    /// with it the swap is refused and counted.
    #[test]
    fn f1_relaxation_swap_that_crosses_a_kept_wall_is_refused() {
        let (p, q, r, s_, h) = (0u32, 1u32, 2u32, 3u32, 0.2);
        let mut pos = vec![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, -0.5, h], [0.0, 0.5, h]];
        pos.extend([[-0.1, 0.0, 0.1], [0.1, 0.0, 0.1], [0.0, 0.0, 0.3]]);
        let wall = [4u32, 5, 6];
        let fills = vec![[p, q, s_], [q, p, r]];
        let run = |guard: bool| -> (bool, usize, Vec<[u32; 3]>, Vec<V3>) {
            let mut pp = pos.clone();
            let edges: HashSet<u64> = fills.iter().flat_map(|t| (0..3).map(move |k| key(t[k], t[(k + 1) % 3]))).collect();
            let near = if guard { NearKept::build(&pp, &[wall], &fills, &[vec![0, 1]]) } else { None };
            assert_eq!(near.is_some(), guard);
            let mut ctx = Ctx { pos: &mut pp, sigma: HashMap::new(), edges, near, pierce_refused: 0 };
            let mut patch = Patch { tris: Vec::new(), alive: Vec::new(), he: HashMap::new() };
            for t in &fills {
                patch.add(*t);
            }
            let swapped = relax_edge(&mut ctx, &mut patch, p, q);
            let refused = ctx.pierce_refused;
            drop(ctx);
            let tris: Vec<[u32; 3]> = patch.tris.iter().zip(&patch.alive).filter(|x| *x.1).map(|x| *x.0).collect();
            (swapped, refused, tris, pp)
        };
        let wall_hits = |tris: &[[u32; 3]], pos: &[V3]| {
            let tri = |t: &[u32; 3]| [pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]];
            tris.iter().filter(|t| tri_tri_hit(tri(t), tri(&wall))).count()
        };
        assert_eq!(wall_hits(&fills, &pos), 0, "the old pair does not cross the wall");
        // the defect: the unguarded swap is made and its triangles cross the kept wall
        let (swapped, _, tris, pp) = run(false);
        assert!(swapped);
        assert_eq!(wall_hits(&tris, &pp), 2);
        // the guard refuses it
        let (swapped, refused, tris, pp) = run(true);
        assert!(!swapped, "the swap across the kept wall must be refused");
        assert_eq!(refused, 1);
        assert_eq!(wall_hits(&tris, &pp), 0);
    }

    /// Measurement table for the hand-back (`cargo test -p fymesher-core --lib h2_table -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn h2_table() {
        println!("case,mode,fill_dev_mean,fill_dev_max,max_dihedral_deg,true_crease_deg,new_self_hits,open_edges,nonmanifold,crease_lines,crease_corners,reverted");
        for c in h2_cases() {
            let open0 = open_edges(&c.faces).0;
            for (mode, crease, label) in [(FillMode::Minimal, false, "minimal"), (FillMode::Refine, false, "refine"), (FillMode::Fair, false, "fair_h1v"), (FillMode::Fair, true, "fair_h2")] {
                let (pos, faces, st) = h2_run(&c, mode, crease);
                let (mean, max) = fill_dev(&pos, &faces, c.nk, &*c.d);
                let (b, nm) = open_edges(&faces);
                println!(
                    "{},{label},{mean:.3e},{max:.3e},{:.1},{},{},{},{nm},{},{},{}",
                    c.name,
                    fill_max_dihedral(&pos, &faces, c.nk),
                    c.crease_deg,
                    fill_self_hits(&pos, &faces, c.nk),
                    b as i64 - open0 as i64,
                    st.crease_lines,
                    st.crease_corners,
                    st.fair_reverted_patches
                );
            }
        }
    }
}
