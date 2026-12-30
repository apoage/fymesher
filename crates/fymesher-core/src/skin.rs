//! FYM-GM1b step 1: ONE outer skin for closed interpenetrating components (the "metaball" look of generated meshes).
//!
//! Method (named sources, nothing invented):
//! - Candidates: vertex-connected components (after an exact position weld) that are closed, edge-manifold,
//!   consistently oriented and of positive volume. Open sheets (cloth), non-manifold parts and inverted shells are
//!   left exactly as they are.
//! - Cuts: triangle-triangle intersection by exact orientation predicates (Shewchuk's adaptive `orient3d`, crate
//!   `robust`) on edge-against-face tests: a curve point is "edge e of one solid crosses face f of the other", keyed by
//!   (e, f), so both faces that share e get the SAME vertex (the topology of the cut is decided by exact signs, only
//!   the point coordinates are rounded). This is the edge-face formulation of mesh arrangements (Zhou, Grinspun, Zorin,
//!   Jacobson 2016 "Mesh arrangements for solid geometry", section 4), restricted to two solids at a time.
//! - Re-triangulation of a cut face: constrained Delaunay triangulation of the face in its dominant-axis projection
//!   (crate `spade`, exact predicates), boundary sub-edges and curve segments as constraints.
//! - Classification: the generalized winding number (Jacobson, Kavan, Sorkine-Hornung 2013 "Robust inside-outside
//!   segmentation using generalized winding numbers") of one face per patch (patches = faces of one solid connected
//!   across non-curve edges) against the other solid: a union keeps the faces whose winding number is < 1/2.
//! - Several solids: iterative pairwise union inside each cluster of overlapping bounding boxes (no triple points).
//!   A buried solid (no crossing, inside the other) is dropped.
//! - Degenerate configurations (exactly coplanar edge / face pairs, e.g. symmetric meshes): the smaller solid is
//!   translated by a tiny generic vector (1e-9, then 1e-7, 1e-5 of the bbox diagonal) and the pair is re-tried
//!   (simulation of a perturbation; Edelsbrunner and Muecke 1990 do this symbolically). A pair that still fails, or
//!   whose result is not a closed manifold, is left as two separate components and counted in `failed_pairs`.
//!
//! Original triangles outside the other solids are kept with their original vertex ids and an identity
//! [`ZipFace`]; every cut triangle carries its source face and the barycentric weights of its corners over that face
//! (for [`crate::zip::carry_attrs`]).

use std::collections::{BTreeMap, HashMap, HashSet};

use serde::{Deserialize, Serialize};
use spade::{ConstrainedDelaunayTriangulation, Point2, Triangulation};

use crate::bvh::Bvh;
use crate::edges::Dsu;
use crate::math::{cross, dot, norm, sub, V3};
use crate::mesh::TriMesh;
use crate::zip::ZipFace;
use crate::{Error, Result};

/// Parameters of [`outer_skin`] (module `skin.outer`).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct SkinParams {
    /// Cut and merge closed components whose surfaces cross (false: only drop buried ones).
    pub cut: bool,
    /// Drop closed components that lie fully inside another closed component.
    pub drop_buried: bool,
    /// At most this many closed components take part, largest volume first; the rest stay as they are (1..=100000).
    pub max_components: usize,
    /// FYM-A14 (opt-in): components by the input's vertex ids, no exact position weld first. For a mesh that
    /// `clean.t210` already welded and whose sheets `cut_sheets` split apart (same positions, different vertex ids): the
    /// weld would glue the sheets back into one non-manifold component that takes no part. Not written when false (the
    /// module's default params keep their bytes).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub keep_vertex_ids: bool,
    /// FYM-C3 (opt-in; `clean` key `close_skin_arrangement`): a pair whose pairwise cut fails (a solid that is not embedded:
    /// folded or self-intersecting, so its own faces cross inside the other's faces) is cut by the local mesh
    /// arrangement instead (every crossing among the faces near the smaller solid, triple points included; Zhou et al.
    /// 2016) and labelled by the winding number of both solids. Not written when false (default bytes).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub resolve_crossings: bool,
    /// FYM-C3b (opt-in; on under either opt-in step of `clean close: outer`): a merged pair whose new curve points
    /// land on another vertex's written (f32) position (the written file would weld them: a collapsed face, an edge
    /// with four faces) counts as a failed attempt (the perturbation retry, then the pair stays apart). Not written
    /// when false (default bytes).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub check_f32: bool,
}

impl Default for SkinParams {
    fn default() -> Self {
        SkinParams {
            cut: true,
            drop_buried: true,
            max_components: 4096,
            keep_vertex_ids: false,
            resolve_crossings: false,
            check_f32: false,
        }
    }
}

impl SkinParams {
    /// Range checks (error names the caller `who`).
    pub fn validate(&self, who: &str) -> Result<()> {
        if !(1..=100_000).contains(&self.max_components) {
            return Err(Error::Invalid(format!("{who}: params: max_components {} must be in 1..=100000", self.max_components)));
        }
        Ok(())
    }
}

/// What [`outer_skin`] did.
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct SkinReport {
    /// vertex-connected components of the input (after the exact weld)
    pub components_in: usize,
    /// components of the output
    pub components_out: usize,
    /// closed, manifold, positively oriented components (the ones that take part)
    pub closed_components: usize,
    /// open or non-manifold components (left as they are)
    pub open_components: usize,
    /// closed components with negative volume (inverted shells, cavities; left as they are)
    pub inverted_components: usize,
    /// pairwise unions with a cut
    pub merged: usize,
    /// solids dropped as fully inside another solid
    pub buried_dropped: usize,
    /// pairs that stayed separate (degenerate after every retry, or the result was not a closed manifold)
    pub failed_pairs: usize,
    /// why attempts failed: `attempt<k>:<reason>` -> count (attempt 0 = unperturbed; a later success still lists
    /// the earlier failures)
    pub failed_reasons: BTreeMap<String, usize>,
    /// FYM-C3: pairs merged by the local arrangement fallback (`resolve_crossings`; absent when 0)
    #[serde(skip_serializing_if = "is_zero")]
    pub arranged_pairs: usize,
    /// pairs that needed the perturbation retry
    pub perturbed_pairs: usize,
    /// largest perturbation translation, share of the bbox diagonal
    pub max_perturb_rel: f64,
    /// faces that were re-triangulated along a cut curve
    pub faces_cut: usize,
    /// triangles made by the re-triangulation (kept ones)
    pub faces_new: usize,
    /// faces removed as inside another solid (input faces and cut pieces)
    pub faces_dropped: usize,
    /// curve points made
    pub intersection_points: usize,
    /// the input is a closed manifold (exact weld view)
    pub watertight_in: bool,
    /// the output is a closed manifold
    pub watertight_out: bool,
    /// boundary edges of the output
    pub boundary_edges_out: usize,
    /// non-manifold edges of the output
    pub nonmanifold_edges_out: usize,
}

fn is_zero(x: &usize) -> bool {
    *x == 0
}

/// edge (u, v), solid side, face: the key of one curve point
type CutKey = (u32, u32, u8, u32);

const IDENT: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

#[derive(Clone, Copy, Debug)]
struct SFace {
    v: [u32; 3],
    src: ZipFace,
    /// the original (welded) input face, when the face is that face unchanged
    orig: Option<u32>,
}

#[derive(Clone, Debug)]
struct Solid {
    faces: Vec<SFace>,
}

enum PairOutcome {
    Merged(Solid, PairStats),
    Disjoint,
    BInside,
    AInside,
    Failed(&'static str),
}

#[derive(Default, Clone, Copy)]
struct PairStats {
    faces_cut: usize,
    faces_new: usize,
    faces_dropped: usize,
    points: usize,
}

#[derive(Clone, Copy)]
enum Cross {
    None,
    Hit(V3),
    Degen,
}

#[inline]
fn c3(p: V3) -> robust::Coord3D<f64> {
    robust::Coord3D { x: p[0], y: p[1], z: p[2] }
}

#[inline]
fn o3(a: V3, b: V3, c: V3, d: V3) -> f64 {
    robust::orient3d(c3(a), c3(b), c3(c), c3(d))
}

#[inline]
fn proj(p: V3, k: usize) -> [f64; 2] {
    [p[(k + 1) % 3], p[(k + 2) % 3]]
}

#[inline]
fn o2(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    robust::orient2d(robust::Coord { x: a[0], y: a[1] }, robust::Coord { x: b[0], y: b[1] }, robust::Coord { x: c[0], y: c[1] })
}

fn dominant_axis(n: V3) -> usize {
    let a = [n[0].abs(), n[1].abs(), n[2].abs()];
    if a[0] >= a[1] && a[0] >= a[2] {
        0
    } else if a[1] >= a[2] {
        1
    } else {
        2
    }
}

/// x (coplanar with abc) in the closed triangle abc (exact in the projection that drops the dominant normal axis)
fn in_tri_closed(x: V3, a: V3, b: V3, c: V3) -> bool {
    let k = dominant_axis(cross(sub(b, a), sub(c, a)));
    let (x, a, b, c) = (proj(x, k), proj(a, k), proj(b, k), proj(c, k));
    let s = [o2(a, b, x), o2(b, c, x), o2(c, a, x)];
    !(s.iter().any(|&v| v > 0.0) && s.iter().any(|&v| v < 0.0))
}

fn seg_seg_closed_2d(p: [f64; 2], q: [f64; 2], a: [f64; 2], b: [f64; 2]) -> bool {
    let d1 = o2(p, q, a);
    let d2 = o2(p, q, b);
    let d3 = o2(a, b, p);
    let d4 = o2(a, b, q);
    if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0)) && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0)) {
        return true;
    }
    let on = |x: [f64; 2], y: [f64; 2], z: [f64; 2]| {
        z[0] >= x[0].min(y[0]) && z[0] <= x[0].max(y[0]) && z[1] >= x[1].min(y[1]) && z[1] <= x[1].max(y[1])
    };
    (d1 == 0.0 && on(p, q, a)) || (d2 == 0.0 && on(p, q, b)) || (d3 == 0.0 && on(a, b, p)) || (d4 == 0.0 && on(a, b, q))
}

/// Segment pq against triangle abc: the crossing point when pq crosses the open triangle transversally, `Degen` when
/// the contact is not transversal (touching an edge / a vertex, coplanar overlap).
fn cross_edge_face(p: V3, q: V3, a: V3, b: V3, c: V3) -> Cross {
    let sp = o3(a, b, c, p);
    let sq = o3(a, b, c, q);
    if sp == 0.0 || sq == 0.0 {
        if sp == 0.0 && sq == 0.0 {
            let k = dominant_axis(cross(sub(b, a), sub(c, a)));
            let (pp, qq, aa, bb, cc) = (proj(p, k), proj(q, k), proj(a, k), proj(b, k), proj(c, k));
            let touch = in_tri_closed(p, a, b, c)
                || in_tri_closed(q, a, b, c)
                || seg_seg_closed_2d(pp, qq, aa, bb)
                || seg_seg_closed_2d(pp, qq, bb, cc)
                || seg_seg_closed_2d(pp, qq, cc, aa);
            return if touch { Cross::Degen } else { Cross::None };
        }
        let x = if sp == 0.0 { p } else { q };
        return if in_tri_closed(x, a, b, c) { Cross::Degen } else { Cross::None };
    }
    if (sp > 0.0) == (sq > 0.0) {
        return Cross::None;
    }
    let t = [o3(p, q, a, b), o3(p, q, b, c), o3(p, q, c, a)];
    let pos = t.iter().filter(|&&v| v > 0.0).count();
    let neg = t.iter().filter(|&&v| v < 0.0).count();
    if pos == 3 || neg == 3 {
        let s = sp / (sp - sq);
        return Cross::Hit([p[0] + s * (q[0] - p[0]), p[1] + s * (q[1] - p[1]), p[2] + s * (q[2] - p[2])]);
    }
    if pos > 0 && neg > 0 {
        return Cross::None;
    }
    Cross::Degen
}

/// Generalized winding number of point `p` w.r.t. the triangles `faces` (Jacobson et al. 2013, eq. 6: solid angle by
/// Van Oosterom and Strackee 1983).
fn winding(pos: &[V3], faces: &[SFace], p: V3) -> f64 {
    let mut w = 0.0;
    for f in faces {
        let a = sub(pos[f.v[0] as usize], p);
        let b = sub(pos[f.v[1] as usize], p);
        let c = sub(pos[f.v[2] as usize], p);
        let (la, lb, lc) = (norm(a), norm(b), norm(c));
        let det = dot(a, cross(b, c));
        let den = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb;
        w += 2.0 * det.atan2(den);
    }
    w / (4.0 * std::f64::consts::PI)
}

/// FYM-GM4: `winding(pos, faces, p) > 0.5`, the same decision for every input: a big solid's sum runs in parallel over
/// fixed chunks (summed in chunk order), and a result within 1e-6 of the threshold is recomputed by the sequential
/// [`winding`] (the parallel sum differs from it only in rounding, far below that margin). A buried debris piece is
/// tested against the whole body this way (the 8 M offset-shell synthetic: 400 pieces x 4 M faces).
fn winding_above_half(pos: &[V3], faces: &[SFace], p: V3) -> bool {
    use rayon::prelude::*;
    const PAR_MIN: usize = 1 << 16;
    if faces.len() < PAR_MIN {
        return winding(pos, faces, p) > 0.5;
    }
    let w: f64 = faces.par_chunks(PAR_MIN).map(|c| winding(pos, c, p)).collect::<Vec<f64>>().iter().sum();
    if (w - 0.5).abs() < 1e-6 {
        return winding(pos, faces, p) > 0.5;
    }
    w > 0.5
}

/// FYM-A14: generalized winding number of `p` against the triangles `tris` (Jacobson et al. 2013), for callers
/// outside this module.
pub(crate) fn winding_tris(pos: &[V3], tris: &[[u32; 3]], p: V3) -> f64 {
    let faces: Vec<SFace> = tris.iter().map(|&v| SFace { v, src: ZipFace { src: 0, bary: IDENT }, orig: None }).collect();
    winding(pos, &faces, p)
}

fn signed_volume(pos: &[V3], faces: &[SFace]) -> f64 {
    let Some(f0) = faces.first() else { return 0.0 };
    let o = pos[f0.v[0] as usize];
    let mut v = 0.0;
    for f in faces {
        let a = sub(pos[f.v[0] as usize], o);
        let b = sub(pos[f.v[1] as usize], o);
        let c = sub(pos[f.v[2] as usize], o);
        v += dot(a, cross(b, c)) / 6.0;
    }
    v
}

/// FYM-GM4c: a big face list's box is reduced in parallel over fixed chunks (min / max are exact: the same box).
fn bbox(pos: &[V3], faces: &[SFace]) -> (V3, V3) {
    use rayon::prelude::*;
    const PAR_MIN: usize = 1 << 16;
    if faces.len() < PAR_MIN {
        return bbox_seq(pos, faces);
    }
    let parts: Vec<(V3, V3)> = faces.par_chunks(PAR_MIN).map(|c| bbox_seq(pos, c)).collect();
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for (l, h) in parts {
        for k in 0..3 {
            lo[k] = lo[k].min(l[k]);
            hi[k] = hi[k].max(h[k]);
        }
    }
    (lo, hi)
}

fn bbox_seq(pos: &[V3], faces: &[SFace]) -> (V3, V3) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for f in faces {
        for &v in &f.v {
            let p = pos[v as usize];
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
    }
    (lo, hi)
}

fn boxes_overlap(a: &(V3, V3), b: &(V3, V3)) -> bool {
    (0..3).all(|k| a.0[k] <= b.1[k] && b.0[k] <= a.1[k])
}

fn tri_box(pos: &[V3], v: [u32; 3]) -> (V3, V3) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &i in &v {
        let p = pos[i as usize];
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    (lo, hi)
}

#[inline]
fn ekey(a: u32, b: u32) -> (u32, u32) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

/// Closed edge-manifold with consistent orientation: every undirected edge has exactly two faces and they use it in
/// opposite directions.
fn closed_oriented(faces: &[SFace]) -> bool {
    let mut directed: HashSet<(u32, u32)> = HashSet::with_capacity(faces.len() * 3);
    for f in faces {
        for i in 0..3 {
            let (a, b) = (f.v[i], f.v[(i + 1) % 3]);
            if a == b || !directed.insert((a, b)) {
                return false;
            }
        }
    }
    directed.iter().all(|&(a, b)| directed.contains(&(b, a)))
}

/// Edge counts of `tris`: (boundary edges, non-manifold edges).
fn edge_defects(tris: &[[u32; 3]]) -> (usize, usize) {
    let mut ec: HashMap<(u32, u32), u32> = HashMap::with_capacity(tris.len() * 2);
    for t in tris {
        for i in 0..3 {
            *ec.entry(ekey(t[i], t[(i + 1) % 3])).or_insert(0) += 1;
        }
    }
    let b = ec.values().filter(|&&c| c == 1).count();
    let n = ec.values().filter(|&&c| c > 2).count();
    (b, n)
}

/// Barycentric weights of `x` over triangle abc, in the projection that drops axis `k`.
fn bary2(x: V3, a: V3, b: V3, c: V3, k: usize) -> [f64; 3] {
    let (x, a, b, c) = (proj(x, k), proj(a, k), proj(b, k), proj(c, k));
    let det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
    let l1 = ((x[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (x[1] - a[1])) / det;
    let l2 = ((b[0] - a[0]) * (x[1] - a[1]) - (x[0] - a[0]) * (b[1] - a[1])) / det;
    [1.0 - l1 - l2, l1, l2]
}

struct Cutter<'a> {
    pos: &'a mut Vec<V3>,
    /// (edge, side of the face, face index in that side) -> curve point id or none
    cache: HashMap<(u32, u32, u8, u32), Option<u32>>,
}

impl Cutter<'_> {
    /// edge (u, v) of one solid against face `f` (index `fi`) of the other solid `side`
    fn edge_face(&mut self, u: u32, v: u32, side: u8, fi: u32, f: [u32; 3]) -> std::result::Result<Option<u32>, ()> {
        let (a, b) = ekey(u, v);
        if let Some(&r) = self.cache.get(&(a, b, side, fi)) {
            return Ok(r);
        }
        let pos = &*self.pos;
        let r = match cross_edge_face(pos[a as usize], pos[b as usize], pos[f[0] as usize], pos[f[1] as usize], pos[f[2] as usize]) {
            Cross::None => None,
            Cross::Degen => return Err(()),
            Cross::Hit(x) => {
                self.pos.push(x);
                Some((self.pos.len() - 1) as u32)
            }
        };
        self.cache.insert((a, b, side, fi), r);
        Ok(r)
    }

    /// FYM-GM4c: [`Self::edge_face`] with the crossing already computed (by [`cross_edge_face`] on the same sorted edge
    /// and face, a pure function of the positions): the same cache, the same point ids in the same order.
    fn edge_face_known(&mut self, u: u32, v: u32, side: u8, fi: u32, c: Cross) -> std::result::Result<Option<u32>, ()> {
        let (a, b) = ekey(u, v);
        if let Some(&r) = self.cache.get(&(a, b, side, fi)) {
            return Ok(r);
        }
        let r = match c {
            Cross::None => None,
            Cross::Degen => return Err(()),
            Cross::Hit(x) => {
                self.pos.push(x);
                Some((self.pos.len() - 1) as u32)
            }
        };
        self.cache.insert((a, b, side, fi), r);
        Ok(r)
    }
}

/// FYM-GM4c: the face pairs of a union with their six edge-face results (see [`crossing_pairs`]).
type PairHits = Vec<(u32, u32, [Cross; 6])>;

/// FYM-GM4c: `FYMESHER_SKIN_REFERENCE=1` (measurement aid, read once) runs [`union_pair`]'s edge-face tests in the
/// sequential reference loop (FYM-GM1's code) instead of [`crossing_pairs`]; outputs are byte-identical (tested).
fn skin_reference() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FYMESHER_SKIN_REFERENCE").is_ok_and(|v| v.trim() == "1"))
}

/// FYM-GM4c: the sequential reference of [`crossing_pairs`] (FYM-GM1's loop: [`Cutter::edge_face`] creates the points
/// in visiting order and returns at the first non-transversal contact). It returns the face pairs with their points
/// already made; the caller's replay then only reads the cache. A pair whose six tests are all `None` is not listed.
fn reference_crossing_pairs(
    cut: &mut Cutter<'_>,
    a: &Solid,
    b: &Solid,
    bb: &(V3, V3),
    bvh: &Bvh,
) -> std::result::Result<PairHits, &'static str> {
    let mut out = Vec::new();
    let mut cand: Vec<u32> = Vec::new();
    for (ia, fa) in a.faces.iter().enumerate() {
        let tb = tri_box(cut.pos, fa.v);
        if !boxes_overlap(&tb, bb) {
            continue;
        }
        bvh.query_box(tb.0, tb.1, &mut cand);
        for &ib in &cand {
            let fb = b.faces[ib as usize].v;
            let mut c = [Cross::None; 6];
            for i in 0..3 {
                match cut.edge_face(fa.v[i], fa.v[(i + 1) % 3], 1, ib, fb) {
                    Err(()) => return Err("degenerate_contact"),
                    Ok(Some(p)) => c[i] = Cross::Hit(cut.pos[p as usize]),
                    Ok(None) => {}
                }
            }
            for i in 0..3 {
                match cut.edge_face(fb[i], fb[(i + 1) % 3], 0, ia as u32, fa.v) {
                    Err(()) => return Err("degenerate_contact"),
                    Ok(Some(p)) => c[3 + i] = Cross::Hit(cut.pos[p as usize]),
                    Ok(None) => {}
                }
            }
            if c.iter().any(|x| !matches!(x, Cross::None)) {
                out.push((ia as u32, ib, c));
            }
        }
    }
    Ok(out)
}

/// FYM-GM4c (RULES 3b): the face pairs of [`union_pair`] whose six edge-face tests are not all `None`, in the order the
/// sequential loop meets them (a-face order, then the BVH's candidate order). The tests read only input vertices
/// (ids below the first new point), so they run in parallel over fixed chunks of a's faces; the caller replays the
/// list in order through [`Cutter::edge_face_known`], which gives the sequential loop's point ids, cache and verdicts
/// exactly (a pair with six `None`s adds nothing there but `None` cache entries, which equal a recomputation).
fn crossing_pairs(pos: &[V3], a: &Solid, b: &Solid, bb: &(V3, V3), bvh: &Bvh) -> PairHits {
    use rayon::prelude::*;
    const CHUNK: usize = 4096;
    let edge = |u: u32, v: u32, f: [u32; 3]| {
        let (x, y) = ekey(u, v);
        cross_edge_face(pos[x as usize], pos[y as usize], pos[f[0] as usize], pos[f[1] as usize], pos[f[2] as usize])
    };
    let one = |ci: usize, ch: &[SFace]| -> PairHits {
        let mut cand: Vec<u32> = Vec::new();
        let mut out = Vec::new();
        for (k, fa) in ch.iter().enumerate() {
            let tb = tri_box(pos, fa.v);
            if !boxes_overlap(&tb, bb) {
                continue;
            }
            bvh.query_box(tb.0, tb.1, &mut cand);
            for &ib in &cand {
                let fb = b.faces[ib as usize].v;
                let mut c = [Cross::None; 6];
                for i in 0..3 {
                    c[i] = edge(fa.v[i], fa.v[(i + 1) % 3], fb);
                    c[3 + i] = edge(fb[i], fb[(i + 1) % 3], fa.v);
                }
                if c.iter().any(|x| !matches!(x, Cross::None)) {
                    out.push(((ci * CHUNK + k) as u32, ib, c));
                }
            }
        }
        out
    };
    if a.faces.len() <= CHUNK {
        return one(0, &a.faces);
    }
    let parts: Vec<PairHits> = a.faces.par_chunks(CHUNK).enumerate().map(|(ci, ch)| one(ci, ch)).collect();
    parts.into_iter().flatten().collect()
}

/// Re-triangulate face `f` along its curve segments. Returns the new triangles (vertex ids) or `Err` when the
/// triangulation is not valid (degenerate projection, crossing constraints).
fn split_face(
    pos: &[V3],
    f: [u32; 3],
    edge_pts: &HashMap<(u32, u32), Vec<u32>>,
    segs: &[(u32, u32)],
) -> std::result::Result<Vec<[u32; 3]>, &'static str> {
    let (a, b, c) = (pos[f[0] as usize], pos[f[1] as usize], pos[f[2] as usize]);
    let n = cross(sub(b, a), sub(c, a));
    let k = dominant_axis(n);
    let flip = n[k] < 0.0;
    let mut cdt: ConstrainedDelaunayTriangulation<Point2<f64>> = ConstrainedDelaunayTriangulation::new();
    let mut h2p: HashMap<usize, u32> = HashMap::new();
    let mut p2h: HashMap<u32, spade::handles::FixedVertexHandle> = HashMap::new();
    // which original edges (0, 1, 2) a point lies on
    let mut on_edge: HashMap<u32, u8> = HashMap::new();
    let mut add = |pid: u32, cdt: &mut ConstrainedDelaunayTriangulation<Point2<f64>>| -> std::result::Result<(), &'static str> {
        if p2h.contains_key(&pid) {
            return Ok(());
        }
        let q = proj(pos[pid as usize], k);
        let h = cdt.insert(Point2::new(q[0], q[1])).map_err(|_| "insert")?;
        if let Some(&other) = h2p.get(&h.index()) {
            if other != pid {
                return Err("same_2d_point");
            }
        }
        h2p.insert(h.index(), pid);
        p2h.insert(pid, h);
        Ok(())
    };
    let mut chains: Vec<Vec<u32>> = Vec::with_capacity(3);
    for i in 0..3 {
        let (u, v) = (f[i], f[(i + 1) % 3]);
        let mut pts: Vec<u32> = edge_pts.get(&ekey(u, v)).cloned().unwrap_or_default();
        let (pu, pv) = (pos[u as usize], pos[v as usize]);
        let d = sub(pv, pu);
        pts.sort_by(|&x, &y| {
            let tx = dot(sub(pos[x as usize], pu), d);
            let ty = dot(sub(pos[y as usize], pu), d);
            tx.total_cmp(&ty).then(x.cmp(&y))
        });
        let mut ch = vec![u];
        ch.extend(pts);
        ch.push(v);
        for &p in &ch {
            *on_edge.entry(p).or_insert(0) |= 1 << i;
        }
        chains.push(ch);
    }
    for ch in &chains {
        for &p in ch {
            add(p, &mut cdt)?;
        }
    }
    for &(p, q) in segs {
        add(p, &mut cdt)?;
        add(q, &mut cdt)?;
    }
    let constrain = |p: u32, q: u32, cdt: &mut ConstrainedDelaunayTriangulation<Point2<f64>>| -> std::result::Result<(), &'static str> {
        let (hp, hq) = (p2h[&p], p2h[&q]);
        if hp == hq {
            return Err("zero_constraint");
        }
        if cdt.exists_constraint(hp, hq) {
            return Ok(());
        }
        if !cdt.can_add_constraint(hp, hq) {
            return Err("crossing_constraints");
        }
        cdt.add_constraint(hp, hq);
        Ok(())
    };
    for ch in &chains {
        for w in ch.windows(2) {
            constrain(w[0], w[1], &mut cdt)?;
        }
    }
    for &(p, q) in segs {
        constrain(p, q, &mut cdt)?;
    }
    let mut out = Vec::new();
    let mut area2 = 0.0;
    for face in cdt.inner_faces() {
        let vs = face.vertices();
        let mut t = [0u32; 3];
        for i in 0..3 {
            t[i] = *h2p.get(&vs[i].fix().index()).ok_or("unmapped_vertex")?;
        }
        // outside slivers between near-collinear points of one original edge
        let common = on_edge.get(&t[0]).copied().unwrap_or(0)
            & on_edge.get(&t[1]).copied().unwrap_or(0)
            & on_edge.get(&t[2]).copied().unwrap_or(0);
        if common != 0 {
            continue;
        }
        if flip {
            t.swap(1, 2);
        }
        let (p0, p1, p2) = (proj(pos[t[0] as usize], k), proj(pos[t[1] as usize], k), proj(pos[t[2] as usize], k));
        let ar = o2(p0, p1, p2);
        let ar = if flip { -ar } else { ar };
        if ar <= 0.0 {
            return Err("nonpositive_triangle");
        }
        area2 += ar;
        out.push(t);
    }
    let want = n[k].abs();
    if (area2 - want).abs() > 1e-6 * want {
        return Err("area_mismatch");
    }
    Ok(out)
}

/// Union of two closed solids (vertex sets disjoint). `pos` grows by the curve points.
/// `ba` = `bbox(pos, &a.faces)` (FYM-GM4c: the caller keeps it while `a` is unchanged; a big accumulated solid's box
/// was recomputed for each of the 8 M synthetic's 400 pairs).
fn union_pair(pos: &mut Vec<V3>, a: &Solid, b: &Solid, ba: (V3, V3)) -> PairOutcome {
    let bb = bbox(pos, &b.faces);
    if !boxes_overlap(&ba, &bb) {
        return PairOutcome::Disjoint;
    }
    // B-local BVH
    let mut bmap: HashMap<u32, u32> = HashMap::new();
    let mut bpos: Vec<V3> = Vec::new();
    let mut btris: Vec<[u32; 3]> = Vec::with_capacity(b.faces.len());
    for f in &b.faces {
        let mut t = [0u32; 3];
        for i in 0..3 {
            t[i] = *bmap.entry(f.v[i]).or_insert_with(|| {
                bpos.push(pos[f.v[i] as usize]);
                (bpos.len() - 1) as u32
            });
        }
        btris.push(t);
    }
    let bvh = Bvh::from_parts(bpos, btris);
    let n0 = pos.len();
    let mut cut = Cutter { pos, cache: HashMap::new() };
    let mut segs_a: BTreeMap<u32, Vec<(u32, u32)>> = BTreeMap::new();
    let mut segs_b: BTreeMap<u32, Vec<(u32, u32)>> = BTreeMap::new();
    // FYM-GM4c: the edge-face tests in parallel, replayed here in the sequential order (same ids, same verdicts);
    // `FYMESHER_SKIN_REFERENCE=1` runs the sequential reference loop instead (the oracle of the fast path)
    let pairs = if skin_reference() { reference_crossing_pairs(&mut cut, a, b, &bb, &bvh) } else { Ok(crossing_pairs(cut.pos, a, b, &bb, &bvh)) };
    let pairs = match pairs {
        Ok(v) => v,
        Err(why) => return PairOutcome::Failed(why),
    };
    for (ia, ib, c) in pairs {
        let fa = &a.faces[ia as usize];
        let fb = b.faces[ib as usize].v;
        let mut pts: Vec<u32> = Vec::with_capacity(2);
        for i in 0..3 {
            match cut.edge_face_known(fa.v[i], fa.v[(i + 1) % 3], 1, ib, c[i]) {
                Err(()) => return PairOutcome::Failed("degenerate_contact"),
                Ok(Some(p)) => pts.push(p),
                Ok(None) => {}
            }
        }
        for i in 0..3 {
            match cut.edge_face_known(fb[i], fb[(i + 1) % 3], 0, ia, c[3 + i]) {
                Err(()) => return PairOutcome::Failed("degenerate_contact"),
                Ok(Some(p)) => pts.push(p),
                Ok(None) => {}
            }
        }
        match pts.len() {
            0 => {}
            2 if pts[0] != pts[1] => {
                segs_a.entry(ia).or_default().push((pts[0], pts[1]));
                segs_b.entry(ib).or_default().push((pts[0], pts[1]));
            }
            _ => return PairOutcome::Failed("face_pair_points"),
        }
    }
    // curve points that lie on an edge of a solid
    let mut edge_pts: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    let mut cache: Vec<(CutKey, Option<u32>)> = cut.cache.into_iter().collect();
    cache.sort_unstable_by_key(|x| x.0);
    for ((u, v, _, _), r) in cache {
        if let Some(p) = r {
            edge_pts.entry((u, v)).or_default().push(p);
        }
    }
    let n_points = pos.len() - n0;
    if n_points == 0 {
        // no crossing: buried or disjoint
        let pa = centroid(pos, a.faces[0].v);
        let pb = centroid(pos, b.faces[0].v);
        if winding_above_half(pos, &a.faces, pb) {
            return PairOutcome::BInside;
        }
        if winding_above_half(pos, &b.faces, pa) {
            return PairOutcome::AInside;
        }
        return PairOutcome::Disjoint;
    }
    let mut stats = PairStats { points: n_points, ..Default::default() };
    // re-triangulate every face that has a segment or a curve point on one of its edges
    let mut pieces: [Vec<SFace>; 2] = [Vec::new(), Vec::new()];
    for (side, (solid, segs)) in [(a, &segs_a), (b, &segs_b)].into_iter().enumerate() {
        // FYM-GM4c: the touched faces are re-triangulated in parallel (split_face is pure); merged below in face order,
        // the first failing face in that order decides, as in the sequential loop
        let touched_of = |fi: usize, f: &SFace| {
            segs.contains_key(&(fi as u32)) || (0..3).any(|i| edge_pts.contains_key(&ekey(f.v[i], f.v[(i + 1) % 3])))
        };
        let touched: Vec<u32> = (0..solid.faces.len()).filter(|&fi| touched_of(fi, &solid.faces[fi])).map(|fi| fi as u32).collect();
        let split: Vec<std::result::Result<Vec<[u32; 3]>, &'static str>> = {
            use rayon::prelude::*;
            let pos_r: &[V3] = pos;
            touched
                .par_iter()
                .map(|&fi| {
                    let s = segs.get(&fi).map(Vec::as_slice).unwrap_or(&[]);
                    split_face(pos_r, solid.faces[fi as usize].v, &edge_pts, s)
                })
                .collect()
        };
        let mut next_touched = 0usize;
        let mut split = split.into_iter();
        for (fi, f) in solid.faces.iter().enumerate() {
            let s = segs.get(&(fi as u32)).map(Vec::as_slice).unwrap_or(&[]);
            if touched.get(next_touched) != Some(&(fi as u32)) {
                pieces[side].push(*f);
                continue;
            }
            next_touched += 1;
            let tris = match split.next().unwrap_or(Err("internal")) {
                Ok(t) => t,
                Err(why) => {
                    dump::note(|| format!("retriangulation side {side} face {fi} ({why}); {} segments, edge points {:?}", s.len(),
                        (0..3).map(|i| edge_pts.get(&ekey(f.v[i], f.v[(i + 1) % 3])).map_or(0, Vec::len)).collect::<Vec<_>>()));
                    return PairOutcome::Failed("retriangulation");
                }
            };
            stats.faces_cut += 1;
            let (p0, p1, p2) = (pos[f.v[0] as usize], pos[f.v[1] as usize], pos[f.v[2] as usize]);
            let k = dominant_axis(cross(sub(p1, p0), sub(p2, p0)));
            for t in tris {
                let mut bary = [[0.0; 3]; 3];
                for c in 0..3 {
                    let l = match f.v.iter().position(|&x| x == t[c]) {
                        Some(i) => {
                            let mut l = [0.0; 3];
                            l[i] = 1.0;
                            l
                        }
                        None => bary2(pos[t[c] as usize], p0, p1, p2, k),
                    };
                    for j in 0..3 {
                        bary[c][j] = l[0] * f.src.bary[0][j] + l[1] * f.src.bary[1][j] + l[2] * f.src.bary[2][j];
                    }
                }
                pieces[side].push(SFace { v: t, src: ZipFace { src: f.src.src, bary }, orig: None });
            }
        }
    }
    // curve edges: edges used by faces of both solids
    let mut side_edges: [HashSet<(u32, u32)>; 2] = [HashSet::new(), HashSet::new()];
    for s in 0..2 {
        for f in &pieces[s] {
            for i in 0..3 {
                side_edges[s].insert(ekey(f.v[i], f.v[(i + 1) % 3]));
            }
        }
    }
    let curve: HashSet<(u32, u32)> = side_edges[0].intersection(&side_edges[1]).copied().collect();
    if curve.is_empty() {
        return PairOutcome::Failed("no_curve");
    }
    let others = [&b.faces, &a.faces];
    let mut kept: Vec<SFace> = Vec::new();
    for s in 0..2 {
        let fs = &pieces[s];
        // patches: faces connected across non-curve edges
        let mut by_edge: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        for (i, f) in fs.iter().enumerate() {
            for j in 0..3 {
                let e = ekey(f.v[j], f.v[(j + 1) % 3]);
                if !curve.contains(&e) {
                    by_edge.entry(e).or_default().push(i as u32);
                }
            }
        }
        let mut dsu = Dsu::new(fs.len());
        for v in by_edge.values() {
            for w in v.windows(2) {
                dsu.union(w[0], w[1]);
            }
        }
        // representative: the largest face of each patch
        let mut rep: BTreeMap<u32, (f64, u32)> = BTreeMap::new();
        for (i, f) in fs.iter().enumerate() {
            let r = dsu.find(i as u32);
            let ar = area(pos, f.v);
            let e = rep.entry(r).or_insert((-1.0, i as u32));
            if ar > e.0 {
                *e = (ar, i as u32);
            }
        }
        // FYM-GM4c: one patch per task (each the same sequential sum: identical verdicts)
        let inside: HashMap<u32, bool> = {
            use rayon::prelude::*;
            let pos_r: &[V3] = pos;
            let reps: Vec<(u32, u32)> = rep.iter().map(|(&r, &(_, i))| (r, i)).collect();
            reps.par_iter().map(|&(r, i)| (r, winding(pos_r, others[s], centroid(pos_r, fs[i as usize].v)) > 0.5)).collect()
        };
        for (i, f) in fs.iter().enumerate() {
            if inside[&dsu.find(i as u32)] {
                stats.faces_dropped += 1;
            } else {
                if f.orig.is_none() {
                    stats.faces_new += 1;
                }
                kept.push(*f);
            }
        }
    }
    if kept.is_empty() {
        return PairOutcome::Failed("empty_result");
    }
    if !closed_oriented(&kept) {
        return PairOutcome::Failed("not_closed_manifold");
    }
    PairOutcome::Merged(Solid { faces: kept }, stats)
}

fn centroid(pos: &[V3], v: [u32; 3]) -> V3 {
    let (a, b, c) = (pos[v[0] as usize], pos[v[1] as usize], pos[v[2] as usize]);
    [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0]
}

fn area(pos: &[V3], v: [u32; 3]) -> f64 {
    let (a, b, c) = (pos[v[0] as usize], pos[v[1] as usize], pos[v[2] as usize]);
    0.5 * norm(cross(sub(b, a), sub(c, a)))
}

/// Union with the perturbation retry: on a degenerate configuration translate `b`'s vertices (exclusive to `b`) by a
/// tiny generic vector and try again. Returns the outcome and the perturbation used (share of `diag`); when a moved
/// configuration succeeds, `moves` gets (now, before) of every vertex of `b`.
#[allow(clippy::too_many_arguments)]
fn union_retry(
    pos: &mut Vec<V3>,
    a: &Solid,
    ba: (V3, V3),
    b: &Solid,
    diag: f64,
    scales: &[f64; 4],
    reasons: &mut BTreeMap<String, usize>,
    arranged: Option<&mut usize>,
    check_f32: bool,
    moves: &mut Vec<(V3, V3)>,
) -> (PairOutcome, f64) {
    let mut arranged = arranged;
    let base = pos.len();
    let dir = [0.618_033_988_749_894_9, 0.414_213_562_373_095_1, 0.302_775_637_731_994_6];
    let mut moved = 0.0;
    let bverts: Vec<u32> = {
        let mut v: Vec<u32> = b.faces.iter().flat_map(|f| f.v).collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    let originals: Vec<V3> = bverts.iter().map(|&v| pos[v as usize]).collect();
    for (attempt, &s) in scales.iter().enumerate() {
        if attempt > 0 {
            for (&v, &o) in bverts.iter().zip(&originals) {
                pos[v as usize] = [o[0] + s * diag * dir[0], o[1] + s * diag * dir[1], o[2] + s * diag * dir[2]];
            }
            moved = s;
        }
        pos.truncate(base);
        match union_pair(pos, a, b, ba) {
            PairOutcome::Failed(r) => {
                *reasons.entry(format!("attempt{attempt}:{r}")).or_insert(0) += 1;
                dump::note(|| format!("attempt {attempt} (move {s:e} x diag): {r}"));
                if let Some(cnt) = arranged.as_mut() {
                    if matches!(r, "retriangulation" | "face_pair_points" | "not_closed_manifold" | "no_curve") {
                        pos.truncate(base);
                        match union_arranged(pos, a, b, diag) {
                            PairOutcome::Merged(u, st) => {
                                **cnt += 1;
                                dump::clear();
                                if moved > 0.0 {
                                    moves.extend(bverts.iter().zip(&originals).map(|(&v, &o)| (pos[v as usize], o)));
                                }
                                return (PairOutcome::Merged(u, st), moved);
                            }
                            PairOutcome::Failed(r2) => {
                                *reasons.entry(format!("attempt{attempt}:{r2}")).or_insert(0) += 1;
                            }
                            _ => {}
                        }
                    }
                }
                continue;
            }
            PairOutcome::Merged(u, _) if check_f32 && f32_collapse(pos, u.faces.iter().map(|f| f.v), base) => {
                *reasons.entry(format!("attempt{attempt}:f32_collapse")).or_insert(0) += 1;
                dump::note(|| format!("attempt {attempt} (move {s:e} x diag): f32_collapse"));
                continue;
            }
            o => {
                dump::clear();
                if moved > 0.0 {
                    moves.extend(bverts.iter().zip(&originals).map(|(&v, &o)| (pos[v as usize], o)));
                }
                return (o, moved);
            }
        }
    }
    // give up: restore b
    pos.truncate(base);
    for (&v, &o) in bverts.iter().zip(&originals) {
        pos[v as usize] = o;
    }
    dump::pair(pos, a, b, diag);
    (PairOutcome::Failed("gave_up"), 0.0)
}

/// Split a `closed_oriented` vertex-component into its edge-connected closed sub-solids when two or more closed 2-manifold
/// solids touch only at pinch vertices; any pinch vertex shared across sub-solids gets a duplicate slot in `pos` so
/// `union_retry` can translate one solid without moving the other (FYM-GM1v).
fn split_pinched_closed_solids(pos: &mut Vec<V3>, faces: Vec<SFace>) -> Vec<Vec<SFace>> {
    let n = faces.len();
    let mut by_edge: HashMap<(u32, u32), [usize; 2]> = HashMap::with_capacity(n * 3 / 2);
    let mut counts: HashMap<(u32, u32), usize> = HashMap::with_capacity(n * 3 / 2);
    for (fi, f) in faces.iter().enumerate() {
        for k in 0..3 {
            let e = ekey(f.v[k], f.v[(k + 1) % 3]);
            let c = counts.entry(e).or_insert(0);
            if *c < 2 {
                by_edge.entry(e).or_insert([fi, fi])[*c] = fi;
            }
            *c += 1;
        }
    }
    let mut dsu = Dsu::new(n);
    for &[a, b] in by_edge.values() {
        dsu.union(a as u32, b as u32);
    }
    let mut groups: BTreeMap<u32, Vec<SFace>> = BTreeMap::new();
    for (fi, f) in faces.into_iter().enumerate() {
        groups.entry(dsu.find(fi as u32)).or_default().push(f);
    }
    if groups.len() <= 1 {
        return groups.into_values().collect();
    }
    let mut claimed: HashSet<u32> = HashSet::new();
    let mut out: Vec<Vec<SFace>> = Vec::with_capacity(groups.len());
    for mut g in groups.into_values() {
        let mut dup: HashMap<u32, u32> = HashMap::new();
        let mut local_claimed: Vec<u32> = Vec::new();
        for f in &mut g {
            let mut changed_v = false;
            for v in &mut f.v {
                if let Some(&nv) = dup.get(v) {
                    *v = nv;
                    changed_v = true;
                } else if claimed.contains(v) {
                    let nv = pos.len() as u32;
                    pos.push(pos[*v as usize]);
                    dup.insert(*v, nv);
                    *v = nv;
                    changed_v = true;
                } else {
                    local_claimed.push(*v);
                }
            }
            if changed_v {
                f.orig = None;
            }
        }
        claimed.extend(local_claimed);
        out.push(g);
    }
    out
}

/// True when `inv` (a negative-volume closed component) intersects at least one positive-volume solid in `solids`
/// (an edge-face crossing or degenerate touch), meaning `inv` is a crossing inside-out solid rather than an enclosed cavity.
fn solid_crosses_any(pos: &[V3], inv: &Solid, solids: &[(f64, Solid)], s_boxes: &[(V3, V3)]) -> bool {
    let ibox = bbox(pos, &inv.faces);
    let mut imap: HashMap<u32, u32> = HashMap::new();
    let mut ipos: Vec<V3> = Vec::new();
    let mut itris: Vec<[u32; 3]> = Vec::with_capacity(inv.faces.len());
    for f in &inv.faces {
        let mut t = [0u32; 3];
        for i in 0..3 {
            t[i] = *imap.entry(f.v[i]).or_insert_with(|| {
                ipos.push(pos[f.v[i] as usize]);
                (ipos.len() - 1) as u32
            });
        }
        itris.push(t);
    }
    let ibvh = Bvh::from_parts(ipos, itris);
    let mut cand: Vec<u32> = Vec::new();
    for (si, (_, s)) in solids.iter().enumerate() {
        if !boxes_overlap(&ibox, &s_boxes[si]) {
            continue;
        }
        for fa in &s.faces {
            let tb = tri_box(pos, fa.v);
            if !boxes_overlap(&tb, &ibox) {
                continue;
            }
            ibvh.query_box(tb.0, tb.1, &mut cand);
            let (a0, a1, a2) = (pos[fa.v[0] as usize], pos[fa.v[1] as usize], pos[fa.v[2] as usize]);
            for &ib in &cand {
                let fb = inv.faces[ib as usize].v;
                let (b0, b1, b2) = (pos[fb[0] as usize], pos[fb[1] as usize], pos[fb[2] as usize]);
                for (p, q) in [(a0, a1), (a1, a2), (a2, a0)] {
                    if !matches!(cross_edge_face(p, q, b0, b1, b2), Cross::None) {
                        return true;
                    }
                }
                for (p, q) in [(b0, b1), (b1, b2), (b2, b0)] {
                    if !matches!(cross_edge_face(p, q, a0, a1, a2), Cross::None) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// ONE outer skin: see the module documentation. Returns the output mesh, one [`ZipFace`] per output face and the
/// report. When nothing changes, the input is returned as it is (same positions, same faces).
pub fn outer_skin(m: &TriMesh, p: &SkinParams) -> Result<(TriMesh, Vec<ZipFace>, SkinReport)> {
    outer_skin_moved(m, p).map(|(mesh, faces, rep, _)| (mesh, faces, rep))
}

/// The output, its faces, the report and the vertex moves of the perturbation retry: (now, before) in order.
pub(crate) type MovedSkin = (TriMesh, Vec<ZipFace>, SkinReport, Vec<(V3, V3)>);

/// [`outer_skin`] that also says which vertex positions the perturbation retry changed (FYM-FIX340b): a caller that
/// follows vertices by position needs them.
pub(crate) fn outer_skin_moved(m: &TriMesh, p: &SkinParams) -> Result<MovedSkin> {
    p.validate("skin.outer")?;
    if m.triangles.iter().any(|t| t.iter().any(|&v| v as usize >= m.positions.len())) {
        return Err(Error::Invalid("skin.outer: the mesh has faces referencing missing vertices".to_string()));
    }
    crate::progress::stage("skin.outer");
    crate::progress::working();
    let identity = || m.triangles.iter().enumerate().map(|(f, _)| ZipFace { src: f as u32, bary: IDENT }).collect::<Vec<_>>();
    let mut rep = SkinReport::default();
    // exact position weld (FYM-A14 `keep_vertex_ids`: the vertex ids as given)
    let (pos, tris): (Vec<V3>, Vec<[u32; 3]>) = if p.keep_vertex_ids {
        (m.positions.clone(), m.triangles.clone())
    } else {
        let mut ids: HashMap<[u64; 3], u32> = HashMap::with_capacity(m.n_verts());
        let mut pos: Vec<V3> = Vec::with_capacity(m.n_verts());
        let remap: Vec<u32> = m
            .positions
            .iter()
            .map(|q| {
                let key = [q[0].to_bits(), q[1].to_bits(), q[2].to_bits()];
                *ids.entry(key).or_insert_with(|| {
                    pos.push(*q);
                    (pos.len() - 1) as u32
                })
            })
            .collect();
        let tris = m.triangles.iter().map(|t| [remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]]).collect();
        (pos, tris)
    };
    let mut pos = pos;
    rep.watertight_in = crate::watertight::topo_summary(m).watertight;
    let (lab, _) = crate::edges::face_components_by_vertex(&tris, pos.len(), |_| true);
    let mut comps: BTreeMap<u32, Vec<SFace>> = BTreeMap::new();
    for (f, t) in tris.iter().enumerate() {
        comps.entry(lab[f]).or_default().push(SFace { v: *t, src: ZipFace { src: f as u32, bary: IDENT }, orig: Some(f as u32) });
    }
    rep.components_in = comps.len();
    let diag = m.bbox_diag().max(f64::MIN_POSITIVE);
    // candidates
    let mut had_pinch_split = false;
    let mut solids: Vec<(f64, Solid)> = Vec::new();
    let mut inv_candidates: Vec<(f64, Solid, Vec<u32>)> = Vec::new();
    let mut cand_faces: HashSet<u32> = HashSet::new();
    for raw_faces in comps.into_values() {
        if !closed_oriented(&raw_faces) {
            rep.open_components += 1;
            continue;
        }
        let sub_solids = split_pinched_closed_solids(&mut pos, raw_faces);
        if sub_solids.len() > 1 {
            had_pinch_split = true;
            rep.components_in += sub_solids.len() - 1;
        }
        for faces in sub_solids {
            let orig_ids: Vec<u32> = faces.iter().map(|f| f.src.src).collect();
            let v = signed_volume(&pos, &faces);
            if v < 0.0 {
                inv_candidates.push((v, Solid { faces }, orig_ids));
                continue;
            }
            if v <= 0.0 {
                rep.inverted_components += 1;
                continue;
            }
            cand_faces.extend(orig_ids);
            solids.push((v, Solid { faces }));
        }
    }
    if !inv_candidates.is_empty() {
        if !solids.is_empty() && p.cut {
            // FYM-C3 fix: the boxes grow with `solids` (a flipped crossing shell joins them; with two or more such
            // shells the next check indexed past the boxes and panicked)
            let mut s_boxes: Vec<(V3, V3)> = solids.iter().map(|s| bbox(&pos, &s.1.faces)).collect();
            for (neg_v, mut inv, orig_ids) in inv_candidates {
                if solid_crosses_any(&pos, &inv, &solids, &s_boxes) {
                    for f in &mut inv.faces {
                        f.v.swap(1, 2);
                        f.src.bary.swap(1, 2);
                        f.orig = None;
                    }
                    cand_faces.extend(orig_ids);
                    s_boxes.push(bbox(&pos, &inv.faces));
                    solids.push((-neg_v, inv));
                } else {
                    rep.inverted_components += 1;
                }
            }
        } else {
            rep.inverted_components += inv_candidates.len();
        }
    }
    rep.closed_components = solids.len();
    // perturbation schedule (share of the diagonal). FYM-A14 / FYM-GM1v: with `keep_vertex_ids` or pinched solids split
    // at shared vertices, parts touch EXACTLY so every such pair needs the move, and a move below f32 resolution would
    // put the moved copies back onto the shared vertices in a written (f32) file: start at 32 f32 ulps of the largest
    // coordinate instead.
    let scales: [f64; 4] = if p.keep_vertex_ids || had_pinch_split {
        let maxabs = m.positions.iter().flat_map(|q| q.iter().map(|x| x.abs())).fold(0.0f64, f64::max);
        let s0 = (32.0 * f32::EPSILON as f64 * maxabs / diag).max(1e-7);
        [0.0, s0, 10.0 * s0, 100.0 * s0]
    } else {
        [0.0, 1e-9, 1e-7, 1e-5]
    };
    solids.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.faces[0].src.src.cmp(&y.1.faces[0].src.src)));
    if solids.len() > p.max_components {
        for (_, dropped) in solids.drain(p.max_components..) {
            for f in &dropped.faces {
                cand_faces.remove(&f.src.src);
            }
        }
    }
    let mut changed = false;
    let mut moves: Vec<(V3, V3)> = Vec::new();
    if solids.len() >= 2 {
        // clusters of overlapping boxes
        let boxes: Vec<(V3, V3)> = solids.iter().map(|s| bbox(&pos, &s.1.faces)).collect();
        let mut dsu = Dsu::new(solids.len());
        for i in 0..solids.len() {
            for j in i + 1..solids.len() {
                if boxes_overlap(&boxes[i], &boxes[j]) {
                    dsu.union(i as u32, j as u32);
                }
            }
        }
        let mut clusters: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for i in 0..solids.len() {
            clusters.entry(dsu.find(i as u32)).or_default().push(i);
        }
        let mut slots: Vec<Option<Solid>> = solids.into_iter().map(|s| Some(s.1)).collect();
        let mut result: Vec<Solid> = Vec::new();
        for members in clusters.into_values() {
            if members.len() == 1 {
                result.push(slots[members[0]].take().unwrap_or(Solid { faces: Vec::new() }));
                continue;
            }
            // members are in volume order (largest first); grow the first by the others, repeat while any changes
            // FYM-GM4: a pair that failed every attempt fails again while `acc` is unchanged (`union_retry` is a pure
            // function of the two solids' vertex positions, which a failed attempt restores), so a repeat is skipped
            // and its counts are replayed: same output and report, without the second full attempt (the 8 M offset
            // shell synthetic retried a 4 M x 4 M pair 4 times more because buried debris counted as progress).
            let mut pool: Vec<(usize, Solid)> = members.iter().filter_map(|&i| slots[i].take().map(|s| (i, s))).collect();
            let mut done: Vec<Solid> = Vec::new();
            let mut failed_memo: HashMap<usize, (u64, Vec<(String, usize)>)> = HashMap::new();
            let mut acc_gen: u64 = 0;
            let mut acc_box: (u64, (V3, V3)) = (0, ([0.0; 3], [0.0; 3]));
            while !pool.is_empty() {
                let mut acc = pool.remove(0).1;
                acc_gen += 1;
                loop {
                    crate::progress::checkpoint();
                    let mut progress = false;
                    let mut rest: Vec<(usize, Solid)> = Vec::new();
                    for (sid, s) in std::mem::take(&mut pool) {
                        if !p.cut && !p.drop_buried {
                            rest.push((sid, s));
                            continue;
                        }
                        if let Some((g, delta)) = failed_memo.get(&sid) {
                            if *g == acc_gen {
                                for (k, c) in delta {
                                    *rep.failed_reasons.entry(k.clone()).or_insert(0) += c;
                                }
                                rep.failed_pairs += 1;
                                rest.push((sid, s));
                                continue;
                            }
                        }
                        let before = rep.failed_reasons.clone();
                        // FYM-GM4c: `acc`'s box once per state (`acc_gen` changes whenever `acc` does)
                        if acc_box.0 != acc_gen {
                            acc_box = (acc_gen, bbox(&pos, &acc.faces));
                        }
                        let arr_cnt = if p.resolve_crossings { Some(&mut rep.arranged_pairs) } else { None };
                        let (o, moved) =
                            union_retry(&mut pos, &acc, acc_box.1, &s, diag, &scales, &mut rep.failed_reasons, arr_cnt, p.check_f32, &mut moves);
                        if matches!(o, PairOutcome::Merged(..) | PairOutcome::AInside) {
                            acc_gen += 1;
                        }
                        match o {
                            PairOutcome::Merged(u, st) if p.cut => {
                                rep.merged += 1;
                                rep.faces_cut += st.faces_cut;
                                rep.faces_new += st.faces_new;
                                rep.faces_dropped += st.faces_dropped;
                                rep.intersection_points += st.points;
                                if moved > 0.0 {
                                    rep.perturbed_pairs += 1;
                                    rep.max_perturb_rel = rep.max_perturb_rel.max(moved);
                                }
                                acc = u;
                                progress = true;
                            }
                            PairOutcome::BInside if p.drop_buried => {
                                rep.buried_dropped += 1;
                                rep.faces_dropped += s.faces.len();
                                progress = true;
                            }
                            PairOutcome::AInside if p.drop_buried => {
                                rep.buried_dropped += 1;
                                rep.faces_dropped += acc.faces.len();
                                acc = s;
                                progress = true;
                            }
                            PairOutcome::Failed(_) => {
                                rep.failed_pairs += 1;
                                let delta: Vec<(String, usize)> = rep
                                    .failed_reasons
                                    .iter()
                                    .filter_map(|(k, &c)| {
                                        let d = c - before.get(k).copied().unwrap_or(0);
                                        (d > 0).then(|| (k.clone(), d))
                                    })
                                    .collect();
                                failed_memo.insert(sid, (acc_gen, delta));
                                rest.push((sid, s));
                            }
                            _ => rest.push((sid, s)),
                        }
                    }
                    pool = rest;
                    if progress {
                        changed = true;
                    }
                    if !progress || pool.is_empty() {
                        break;
                    }
                }
                done.push(acc);
            }
            result.extend(done);
        }
        if changed {
            let (out, faces, rep) = assemble(&tris, pos, &cand_faces, &result, rep);
            return Ok((out, faces, rep, moves));
        }
    }
    if !changed {
        let (b, n) = edge_defects(&tris);
        rep.components_out = rep.components_in;
        rep.watertight_out = rep.watertight_in;
        rep.boundary_edges_out = b;
        rep.nonmanifold_edges_out = n;
        return Ok((m.clone(), identity(), rep, moves));
    }
    unreachable!("changed is handled above")
}

/// Output: faces that are not part of a solid and original faces that survive, in input order; then the cut pieces;
/// unreferenced vertices removed (order kept).
fn assemble(
    tris: &[[u32; 3]],
    pos: Vec<V3>,
    cand_faces: &HashSet<u32>,
    result: &[Solid],
    mut rep: SkinReport,
) -> (TriMesh, Vec<ZipFace>, SkinReport) {
    let mut keep_orig: HashSet<u32> = HashSet::new();
    let mut new_faces: Vec<SFace> = Vec::new();
    for s in result {
        for f in &s.faces {
            match f.orig {
                Some(o) => {
                    keep_orig.insert(o);
                }
                None => new_faces.push(*f),
            }
        }
    }
    let mut out_t: Vec<[u32; 3]> = Vec::with_capacity(tris.len());
    let mut out_z: Vec<ZipFace> = Vec::with_capacity(tris.len());
    for (f, t) in tris.iter().enumerate() {
        let f32_ = f as u32;
        if !cand_faces.contains(&f32_) || keep_orig.contains(&f32_) {
            out_t.push(*t);
            out_z.push(ZipFace { src: f32_, bary: IDENT });
        }
    }
    for f in new_faces {
        out_t.push(f.v);
        out_z.push(f.src);
    }
    let mut out = TriMesh::new(pos, out_t);
    out.remove_unreferenced();
    let (b, n) = edge_defects(&out.triangles);
    rep.boundary_edges_out = b;
    rep.nonmanifold_edges_out = n;
    rep.watertight_out = crate::watertight::topo_summary(&out).watertight;
    rep.components_out = crate::zip::topo(&out.triangles, out.n_verts()).components;
    (out, out_z, rep)
}

/// FYM-C3 diagnosis aid: with the environment variable `FYMESHER_SKIN_DUMP_DIR` set, every pair that stays separate is
/// written there as `pair<k>.obj` (the faces of both solids whose boxes touch the other solid's box; groups `a`, `b`;
/// positions in full f64 precision) plus `pair<k>.txt` (why each attempt failed). Off (no cost) when unset.
mod dump {
    use super::*;
    use std::sync::Mutex;

    static NOTES: Mutex<Vec<String>> = Mutex::new(Vec::new());
    static COUNT: Mutex<usize> = Mutex::new(0);

    fn dir() -> Option<std::path::PathBuf> {
        std::env::var_os("FYMESHER_SKIN_DUMP_DIR").map(std::path::PathBuf::from)
    }

    pub(super) fn note(f: impl FnOnce() -> String) {
        if dir().is_some() {
            if let Ok(mut n) = NOTES.lock() {
                n.push(f());
            }
        }
    }

    pub(super) fn clear() {
        if dir().is_some() {
            if let Ok(mut n) = NOTES.lock() {
                n.clear();
            }
        }
    }

    pub(super) fn pair(pos: &[V3], a: &Solid, b: &Solid, diag: f64) {
        let Some(d) = dir() else { return };
        let notes = NOTES.lock().map(|mut n| std::mem::take(&mut *n)).unwrap_or_default();
        let k = {
            let Ok(mut c) = COUNT.lock() else { return };
            *c += 1;
            *c
        };
        let grow = |bx: (V3, V3)| -> (V3, V3) {
            let g = 1e-3 * diag;
            ([bx.0[0] - g, bx.0[1] - g, bx.0[2] - g], [bx.1[0] + g, bx.1[1] + g, bx.1[2] + g])
        };
        let (ba, bb) = (grow(bbox(pos, &a.faces)), grow(bbox(pos, &b.faces)));
        let mut obj = String::new();
        let mut ids: HashMap<u32, usize> = HashMap::new();
        let mut body = String::new();
        for (name, s, other) in [("a", a, bb), ("b", b, ba)] {
            body.push_str(&format!("g {name}\n"));
            for f in &s.faces {
                if !boxes_overlap(&tri_box(pos, f.v), &other) {
                    continue;
                }
                let mut t = [0usize; 3];
                for i in 0..3 {
                    let n = ids.len() + 1;
                    t[i] = *ids.entry(f.v[i]).or_insert_with(|| {
                        let p = pos[f.v[i] as usize];
                        obj.push_str(&format!("v {} {} {}\n", p[0], p[1], p[2]));
                        n
                    });
                }
                body.push_str(&format!("f {} {} {}\n", t[0], t[1], t[2]));
            }
        }
        obj.push_str(&body);
        let _ = std::fs::create_dir_all(&d);
        let _ = std::fs::write(d.join(format!("pair{k}.obj")), obj);
        let txt = format!(
            "a faces {} (closed {}), b faces {} (closed {})\n{}\n",
            a.faces.len(),
            closed_oriented(&a.faces),
            b.faces.len(),
            closed_oriented(&b.faces),
            notes.join("\n")
        );
        let _ = std::fs::write(d.join(format!("pair{k}.txt")), txt);
    }
}

/// FYM-C3: local mesh arrangement of a triangle soup (Zhou, Grinspun, Zorin, Jacobson 2016, "Mesh arrangements for
/// solid geometry", sections 4-5, restricted to a local set of faces): every pair of faces in the set that crosses
/// (faces of one solid included, so a self-intersecting solid is cut against itself) gets its intersection segment
/// from exact edge-against-face signs (Shewchuk orient3d); where two segments cross inside a face (a triple point,
/// three faces meet) all three faces get the same new vertex; each touched face is re-triangulated by a constrained
/// Delaunay triangulation of its segments; the pieces are labelled by the generalized winding number (Jacobson,
/// Kavan, Sorkine-Hornung 2013) on both sides of each patch.
mod arrange {
    use super::*;
    use rayon::prelude::*;

    pub(super) struct Arr {
        /// one entry per piece (faces of the set that were not cut are passed through unchanged)
        pub pieces: Vec<SFace>,
        /// edges of the intersection curves
        pub curve: HashSet<(u32, u32)>,
        pub faces_cut: usize,
        pub points: usize,
        pub triple_points: usize,
    }

    type Cache = HashMap<(u32, u32, u32), Option<u32>>;

    fn edge_face(cache: &mut Cache, pos: &mut Vec<V3>, u: u32, v: u32, fi: u32, f: [u32; 3]) -> std::result::Result<Option<u32>, &'static str> {
        let (a, b) = ekey(u, v);
        if let Some(&r) = cache.get(&(a, b, fi)) {
            return Ok(r);
        }
        let r = match cross_edge_face(pos[a as usize], pos[b as usize], pos[f[0] as usize], pos[f[1] as usize], pos[f[2] as usize]) {
            Cross::None => None,
            Cross::Degen => return Err("degenerate_contact"),
            Cross::Hit(x) => {
                pos.push(x);
                Some((pos.len() - 1) as u32)
            }
        };
        cache.insert((a, b, fi), r);
        Ok(r)
    }

    /// The intersection segment of soup faces `i` < `j` (end point ids), `None` when they do not cross. Faces that
    /// share an edge are taken as meeting only along it; faces that share one vertex meet in a segment from it.
    fn pair_segment(cache: &mut Cache, pos: &mut Vec<V3>, i: u32, fi: [u32; 3], j: u32, fj: [u32; 3]) -> std::result::Result<Option<(u32, u32)>, &'static str> {
        let shared: Vec<u32> = fi.iter().filter(|v| fj.contains(v)).copied().collect();
        let mut pts: Vec<u32> = Vec::with_capacity(2);
        match shared.len() {
            3 => return Err("duplicate_face"),
            2 => return Ok(None),
            1 => {
                let v = shared[0];
                for (fa, jb, fb) in [(fi, j, fj), (fj, i, fi)] {
                    let o: Vec<u32> = fa.iter().copied().filter(|&x| x != v).collect();
                    if let Some(p) = edge_face(cache, pos, o[0], o[1], jb, fb)? {
                        pts.push(p);
                    }
                }
                return match pts.len() {
                    0 => Ok(None),
                    1 => Ok(Some((v, pts[0]))),
                    _ => Err("shared_vertex_points"),
                };
            }
            _ => {}
        }
        for i3 in 0..3 {
            if let Some(p) = edge_face(cache, pos, fi[i3], fi[(i3 + 1) % 3], j, fj)? {
                pts.push(p);
            }
        }
        for i3 in 0..3 {
            if let Some(p) = edge_face(cache, pos, fj[i3], fj[(i3 + 1) % 3], i, fi)? {
                pts.push(p);
            }
        }
        pts.dedup();
        match pts.len() {
            0 => Ok(None),
            2 if pts[0] != pts[1] => Ok(Some((pts[0], pts[1]))),
            _ => Err("face_pair_points"),
        }
    }

    /// Exact crossing test of two faces of one mesh (shared corners handled as [`pair_segment`]); `Err` = a
    /// degenerate contact (counted as crossing by callers that count).
    pub(super) fn faces_cross(pos: &[V3], fi: [u32; 3], fj: [u32; 3]) -> bool {
        let shared: Vec<u32> = fi.iter().filter(|v| fj.contains(v)).copied().collect();
        let hit = |p: u32, q: u32, f: [u32; 3]| -> bool {
            !matches!(cross_edge_face(pos[p as usize], pos[q as usize], pos[f[0] as usize], pos[f[1] as usize], pos[f[2] as usize]), Cross::None)
        };
        match shared.len() {
            3 | 2 => false,
            1 => {
                let v = shared[0];
                [(fi, fj), (fj, fi)].iter().any(|&(fa, fb)| {
                    let o: Vec<u32> = fa.iter().copied().filter(|&x| x != v).collect();
                    hit(o[0], o[1], fb)
                })
            }
            _ => (0..3).any(|k| hit(fi[k], fi[(k + 1) % 3], fj)) || (0..3).any(|k| hit(fj[k], fj[(k + 1) % 3], fi)),
        }
    }

    /// Cut the soup `s` along all its crossings (see the module doc). `pos` grows by the new points.
    pub(super) fn arrange(pos: &mut Vec<V3>, s: &[SFace]) -> std::result::Result<Arr, &'static str> {
        let n = s.len();
        let n0 = pos.len();
        let mut lmap: HashMap<u32, u32> = HashMap::new();
        let mut lpos: Vec<V3> = Vec::new();
        let mut ltris: Vec<[u32; 3]> = Vec::with_capacity(n);
        for f in s {
            let mut t = [0u32; 3];
            for i in 0..3 {
                t[i] = *lmap.entry(f.v[i]).or_insert_with(|| {
                    lpos.push(pos[f.v[i] as usize]);
                    (lpos.len() - 1) as u32
                });
            }
            ltris.push(t);
        }
        let bvh = Bvh::from_parts(lpos, ltris);
        let mut cache: Cache = HashMap::new();
        // segments: (face i, face j, p, q), i < j
        let mut segs: Vec<(u32, u32, u32, u32)> = Vec::new();
        let mut cand: Vec<u32> = Vec::new();
        for i in 0..n {
            let tb = tri_box(pos, s[i].v);
            bvh.query_box(tb.0, tb.1, &mut cand);
            for &j in &cand {
                if (j as usize) <= i {
                    continue;
                }
                if let Some((p, q)) = pair_segment(&mut cache, pos, i as u32, s[i].v, j, s[j as usize].v)? {
                    segs.push((i as u32, j, p, q));
                }
            }
        }
        let mut face_segs: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut seg_of_pair: HashMap<(u32, u32), usize> = HashMap::new();
        for (k, &(i, j, _, _)) in segs.iter().enumerate() {
            face_segs[i as usize].push(k);
            face_segs[j as usize].push(k);
            seg_of_pair.insert((i, j), k);
        }
        // triple points: two segments crossing inside one face
        let mut inner: Vec<Vec<u32>> = vec![Vec::new(); segs.len()];
        let mut triple: BTreeMap<[u32; 3], u32> = BTreeMap::new();
        for f in 0..n {
            let ls = &face_segs[f];
            if ls.len() < 2 {
                continue;
            }
            let fv = s[f].v;
            let k = dominant_axis(cross(sub(pos[fv[1] as usize], pos[fv[0] as usize]), sub(pos[fv[2] as usize], pos[fv[0] as usize])));
            for x in 0..ls.len() {
                for y in x + 1..ls.len() {
                    let (sa, sb) = (segs[ls[x]], segs[ls[y]]);
                    let (pa, qa, pb, qb) = (sa.2, sa.3, sb.2, sb.3);
                    if pa == pb || pa == qb || qa == pb || qa == qb {
                        continue;
                    }
                    let (pp, qq, rr, ss) = (proj(pos[pa as usize], k), proj(pos[qa as usize], k), proj(pos[pb as usize], k), proj(pos[qb as usize], k));
                    let d1 = o2(pp, qq, rr);
                    let d2 = o2(pp, qq, ss);
                    let d3 = o2(rr, ss, pp);
                    let d4 = o2(rr, ss, qq);
                    if d1 == 0.0 || d2 == 0.0 || d3 == 0.0 || d4 == 0.0 {
                        if seg_seg_closed_2d(pp, qq, rr, ss) {
                            return Err("touching_segments");
                        }
                        continue;
                    }
                    if (d1 > 0.0) == (d2 > 0.0) || (d3 > 0.0) == (d4 > 0.0) {
                        continue;
                    }
                    let other = |sg: (u32, u32, u32, u32)| if sg.0 as usize == f { sg.1 } else { sg.0 };
                    let (g1, g2) = (other(sa), other(sb));
                    if g1 == g2 {
                        return Err("double_segment");
                    }
                    let mut key = [f as u32, g1, g2];
                    key.sort_unstable();
                    let t = match triple.get(&key) {
                        Some(&t) => t,
                        None => {
                            // the crossing on segment a, by the 2D signs (|d1| + |d2| > 0 here)
                            let w = d1 / (d1 - d2);
                            let (p3, q3) = (pos[pa as usize], pos[qa as usize]);
                            pos.push([p3[0] + w * (q3[0] - p3[0]), p3[1] + w * (q3[1] - p3[1]), p3[2] + w * (q3[2] - p3[2])]);
                            let t = (pos.len() - 1) as u32;
                            triple.insert(key, t);
                            t
                        }
                    };
                    inner[ls[x]].push(t);
                    inner[ls[y]].push(t);
                    let (a1, b1) = if g1 < g2 { (g1, g2) } else { (g2, g1) };
                    if let Some(&k3) = seg_of_pair.get(&(a1, b1)) {
                        inner[k3].push(t);
                    }
                }
            }
        }
        // sub-segments per face
        let mut sub_segs: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n];
        let mut curve: HashSet<(u32, u32)> = HashSet::new();
        for (k, &(i, j, p, q)) in segs.iter().enumerate() {
            let mut pts = std::mem::take(&mut inner[k]);
            pts.sort_unstable();
            pts.dedup();
            let (pp, qq) = (pos[p as usize], pos[q as usize]);
            let d = sub(qq, pp);
            pts.sort_by(|&x, &y| dot(sub(pos[x as usize], pp), d).total_cmp(&dot(sub(pos[y as usize], pp), d)).then(x.cmp(&y)));
            let mut chain = vec![p];
            chain.extend(pts);
            chain.push(q);
            for w in chain.windows(2) {
                sub_segs[i as usize].push((w[0], w[1]));
                sub_segs[j as usize].push((w[0], w[1]));
                curve.insert(ekey(w[0], w[1]));
            }
        }
        let mut edge_pts: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        let mut cache: Vec<((u32, u32, u32), Option<u32>)> = cache.into_iter().collect();
        cache.sort_unstable_by_key(|x| x.0);
        for ((u, v, _), r) in cache {
            if let Some(p) = r {
                let e = edge_pts.entry((u, v)).or_default();
                if !e.contains(&p) {
                    e.push(p);
                }
            }
        }
        let mut pieces: Vec<SFace> = Vec::with_capacity(n);
        let mut faces_cut = 0;
        for (fi, f) in s.iter().enumerate() {
            let sg = &sub_segs[fi];
            let touched = !sg.is_empty() || (0..3).any(|i| edge_pts.contains_key(&ekey(f.v[i], f.v[(i + 1) % 3])));
            if !touched {
                pieces.push(*f);
                continue;
            }
            // segments from a shared corner end on the corner itself: drop zero-length ones
            let sg: Vec<(u32, u32)> = sg.iter().copied().filter(|e| e.0 != e.1).collect();
            let tris = split_face(pos, f.v, &edge_pts, &sg)?;
            faces_cut += 1;
            pieces.extend(pieces_of(pos, f, tris));
        }
        Ok(Arr { pieces, curve, faces_cut, points: pos.len() - n0, triple_points: triple.len() })
    }

    /// The cut triangles of face `f` as [`SFace`]s (barycentric source weights over `f`'s source).
    pub(super) fn pieces_of(pos: &[V3], f: &SFace, tris: Vec<[u32; 3]>) -> Vec<SFace> {
        let (p0, p1, p2) = (pos[f.v[0] as usize], pos[f.v[1] as usize], pos[f.v[2] as usize]);
        let k = dominant_axis(cross(sub(p1, p0), sub(p2, p0)));
        tris.into_iter()
            .map(|t| {
                let mut bary = [[0.0; 3]; 3];
                for c in 0..3 {
                    let l = match f.v.iter().position(|&x| x == t[c]) {
                        Some(i) => {
                            let mut l = [0.0; 3];
                            l[i] = 1.0;
                            l
                        }
                        None => bary2(pos[t[c] as usize], p0, p1, p2, k),
                    };
                    for j in 0..3 {
                        bary[c][j] = l[0] * f.src.bary[0][j] + l[1] * f.src.bary[1][j] + l[2] * f.src.bary[2][j];
                    }
                }
                SFace { v: t, src: ZipFace { src: f.src.src, bary }, orig: None }
            })
            .collect()
    }

    /// Generalized winding number of `p` against `tris` (deterministic: fixed chunks, summed in order).
    pub(super) fn winding_par(pos: &[V3], tris: &[[u32; 3]], p: V3) -> f64 {
        let parts: Vec<f64> = tris
            .par_chunks(1 << 15)
            .map(|ch| {
                let mut w = 0.0;
                for t in ch {
                    let a = sub(pos[t[0] as usize], p);
                    let b = sub(pos[t[1] as usize], p);
                    let c = sub(pos[t[2] as usize], p);
                    let (la, lb, lc) = (norm(a), norm(b), norm(c));
                    let det = dot(a, cross(b, c));
                    let den = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb;
                    w += 2.0 * det.atan2(den);
                }
                w
            })
            .collect();
        parts.iter().sum::<f64>() / (4.0 * std::f64::consts::PI)
    }

    /// Union labelling (Zhou et al. 2016, section 5, with the winding number `wn` of the whole input): a patch
    /// (pieces joined across non-curve edges) is kept when the point just outside its largest piece has winding
    /// number < 1/2 and the point just inside has >= 1/2 (the patch bounds the region "winding number > 0").
    pub(super) fn label(pos: &[V3], pieces: &[SFace], curve: &HashSet<(u32, u32)>, wn: &dyn Fn(V3) -> f64) -> Vec<bool> {
        let mut by_edge: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        for (i, f) in pieces.iter().enumerate() {
            for j in 0..3 {
                let e = ekey(f.v[j], f.v[(j + 1) % 3]);
                if !curve.contains(&e) {
                    by_edge.entry(e).or_default().push(i as u32);
                }
            }
        }
        let mut dsu = Dsu::new(pieces.len());
        let mut keys: Vec<&(u32, u32)> = by_edge.keys().collect();
        keys.sort_unstable();
        for e in keys {
            for w in by_edge[e].windows(2) {
                dsu.union(w[0], w[1]);
            }
        }
        let mut rep: BTreeMap<u32, (f64, u32)> = BTreeMap::new();
        for (i, f) in pieces.iter().enumerate() {
            let r = dsu.find(i as u32);
            let ar = area(pos, f.v);
            let e = rep.entry(r).or_insert((-1.0, i as u32));
            if ar > e.0 {
                *e = (ar, i as u32);
            }
        }
        let mut keep_patch: HashMap<u32, bool> = HashMap::new();
        for (&r, &(ar, i)) in &rep {
            let f = pieces[i as usize].v;
            let (a, b, c) = (pos[f[0] as usize], pos[f[1] as usize], pos[f[2] as usize]);
            let nn = cross(sub(b, a), sub(c, a));
            let ln = norm(nn);
            if ln <= 0.0 || ar <= 0.0 {
                keep_patch.insert(r, false);
                continue;
            }
            let n = [nn[0] / ln, nn[1] / ln, nn[2] / ln];
            let cen = centroid(pos, f);
            let eps = 1e-4 * (2.0 * ar).sqrt();
            let out = wn([cen[0] + eps * n[0], cen[1] + eps * n[1], cen[2] + eps * n[2]]);
            let inn = wn([cen[0] - eps * n[0], cen[1] - eps * n[1], cen[2] - eps * n[2]]);
            keep_patch.insert(r, out < 0.5 && inn >= 0.5);
        }
        (0..pieces.len()).map(|i| keep_patch[&dsu.find(i as u32)]).collect()
    }
}

/// FYM-C3: union of two closed solids by the local arrangement ([`arrange`]): the soup is every face of `b` and the
/// faces of `a` whose boxes touch `b`'s box; crossings inside `a` or `b` (a solid that is not embedded: folded or
/// self-intersecting) are cut too. The fallback of [`union_pair`] when the pairwise cut fails.
fn union_arranged(pos: &mut Vec<V3>, a: &Solid, b: &Solid, diag: f64) -> PairOutcome {
    let g = 1e-6 * diag;
    let bb0 = bbox(pos, &b.faces);
    let bb = ([bb0.0[0] - g, bb0.0[1] - g, bb0.0[2] - g], [bb0.1[0] + g, bb0.1[1] + g, bb0.1[2] + g]);
    let mut soup: Vec<SFace> = b.faces.clone();
    let mut rest: Vec<SFace> = Vec::with_capacity(a.faces.len());
    for f in &a.faces {
        if boxes_overlap(&tri_box(pos, f.v), &bb) {
            soup.push(*f);
        } else {
            rest.push(*f);
        }
    }
    if soup.len() > MAX_SOUP_FACES {
        return PairOutcome::Failed("arrangement_soup_too_big");
    }
    let new_from = pos.len();
    let arr = match arrange::arrange(pos, &soup) {
        Ok(x) => x,
        Err(r) => {
            dump::note(|| format!("arrangement: {r}"));
            return PairOutcome::Failed(r);
        }
    };
    if arr.points == 0 {
        return PairOutcome::Failed("arrangement_no_points");
    }
    let at: Vec<[u32; 3]> = a.faces.iter().map(|f| f.v).collect();
    let bt: Vec<[u32; 3]> = b.faces.iter().map(|f| f.v).collect();
    let p: &[V3] = pos;
    let wn = |x: V3| arrange::winding_par(p, &at, x) + arrange::winding_par(p, &bt, x);
    let keep = arrange::label(p, &arr.pieces, &arr.curve, &wn);
    let mut st = PairStats { points: arr.points, faces_cut: arr.faces_cut, ..Default::default() };
    let mut kept = rest;
    for (f, k) in arr.pieces.iter().zip(&keep) {
        if *k {
            if f.orig.is_none() {
                st.faces_new += 1;
            }
            kept.push(*f);
        } else {
            st.faces_dropped += 1;
        }
    }
    if !closed_oriented(&kept) {
        dump::note(|| "arrangement: result not a closed manifold".into());
        return PairOutcome::Failed("arrangement_not_closed");
    }
    if c3b_guard() && f32_collapse(pos, kept.iter().map(|f| f.v), new_from) {
        dump::note(|| "arrangement: a new vertex collapses onto another in f32".into());
        return PairOutcome::Failed("arrangement_f32_collapse");
    }
    PairOutcome::Merged(Solid { faces: kept }, st)
}

/// One region of [`resolve_self_crossings`]: arrange the soup `cand`, label it against the whole surface, check
/// that the kept pieces join the faces around the soup as a closed manifold. Returns (kept pieces, faces cut, pieces
/// dropped, triple points).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn try_region(
    pos: &mut Vec<V3>,
    tris: &[[u32; 3]],
    cand: &[u32],
    removed: &[bool],
    vf: &[u32],
    off: &[u32],
    nv: usize,
    added_dir: &HashMap<(u32, u32), i32>,
) -> std::result::Result<(Vec<SFace>, usize, usize, usize), &'static str> {
    let soup: Vec<SFace> =
        cand.iter().map(|&f| SFace { v: tris[f as usize], src: ZipFace { src: f, bary: IDENT }, orig: Some(f) }).collect();
    let new_from = pos.len();
    let arr = arrange::arrange(pos, &soup)?;
    let p: &[V3] = pos;
    let wn = |x: V3| arrange::winding_par(p, tris, x);
    let keep = arrange::label(p, &arr.pieces, &arr.curve, &wn);
    let kept: Vec<SFace> = arr.pieces.iter().zip(&keep).filter(|x| *x.1).map(|x| *x.0).collect();
    if c3b_guard() && f32_collapse(p, kept.iter().map(|f| f.v).chain(cand.iter().map(|&f| tris[f as usize])), new_from) {
        return Err("f32_collapse");
    }
    // closure: every edge of the kept pieces and of the soup faces is used once each way by the kept pieces plus the
    // faces outside the soup
    let in_soup: HashSet<u32> = cand.iter().copied().collect();
    let mut dir: HashMap<(u32, u32), i32> = HashMap::new();
    let mut edges: HashSet<(u32, u32)> = HashSet::new();
    for f in kept.iter().map(|f| f.v).chain(cand.iter().map(|&f| tris[f as usize])) {
        for i in 0..3 {
            edges.insert(ekey(f[i], f[(i + 1) % 3]));
        }
    }
    for f in &kept {
        for i in 0..3 {
            *dir.entry((f.v[i], f.v[(i + 1) % 3])).or_insert(0) += 1;
        }
    }
    for &(u, v) in &edges {
        // FYM-C3b fix: the pieces earlier regions added count too (their soups are disjoint from this one, but they
        // can share an edge with it; C3 counted only the input faces outside every soup)
        let mut cnt = [
            dir.get(&(u, v)).copied().unwrap_or(0) + added_dir.get(&(u, v)).copied().unwrap_or(0),
            dir.get(&(v, u)).copied().unwrap_or(0) + added_dir.get(&(v, u)).copied().unwrap_or(0),
        ];
        if (u as usize) < nv {
            for &f in &vf[off[u as usize] as usize..off[u as usize + 1] as usize] {
                if in_soup.contains(&f) || removed[f as usize] {
                    continue;
                }
                let t = tris[f as usize];
                for i in 0..3 {
                    let (a, b) = (t[i], t[(i + 1) % 3]);
                    if (a, b) == (u, v) {
                        cnt[0] += 1;
                    } else if (a, b) == (v, u) {
                        cnt[1] += 1;
                    }
                }
            }
        }
        if cnt != [0, 0] && cnt != [1, 1] {
            return Err("not_closed");
        }
    }
    let dropped = keep.iter().filter(|k| !**k).count();
    Ok((kept, arr.faces_cut, dropped, arr.triple_points))
}

/// FYM-C3b: the arrangement steps refuse a soup above this many faces (time and memory: a region grown to a big box
/// pulled millions of faces into one arrangement on the owner's reference, 7.1 GB peak).
pub const MAX_SOUP_FACES: usize = 250_000;

/// FYM-C3b fix of C3's regression: true when a vertex made by an arrangement (id >= `new_from`) lands on the same
/// written (f32) position as another vertex of `faces` (the written file would weld them: a collapsed face or an edge
/// with four faces; C3's closure checks compared vertex ids in f64 and could not see it).
fn f32_collapse(pos: &[V3], faces: impl Iterator<Item = [u32; 3]> + Clone, new_from: usize) -> bool {
    // the new vertices' keys first (few), then every vertex of `faces` against them
    let mut new_keys: HashMap<[u32; 3], u32> = HashMap::new();
    for v in faces.clone().flatten().filter(|&v| v as usize >= new_from) {
        let k = crate::watertight::key(&pos[v as usize]);
        match new_keys.get(&k) {
            Some(&o) if o != v => return true,
            Some(_) => {}
            None => {
                new_keys.insert(k, v);
            }
        }
    }
    if new_keys.is_empty() {
        return false;
    }
    faces.flatten().filter(|&v| (v as usize) < new_from).any(|v| new_keys.contains_key(&crate::watertight::key(&pos[v as usize])))
}

/// FYM-C3b: boundary + non-manifold edges of `tris` after the weld of the written file (f32 positions, the weld
/// `watertight` uses; an edge used by other than one face each way), and the faces on them.
fn pos_defect_faces(pos: &[V3], tris: &[[u32; 3]]) -> (usize, Vec<u32>) {
    let mut ids: HashMap<[u32; 3], u32> = HashMap::with_capacity(pos.len());
    let w: Vec<u32> = pos
        .iter()
        .map(|q| {
            let n = ids.len() as u32;
            *ids.entry(crate::watertight::key(q)).or_insert(n)
        })
        .collect();
    drop(ids);
    let mut es: Vec<(u32, u32, bool, u32)> = Vec::with_capacity(3 * tris.len());
    for (f, t) in tris.iter().enumerate() {
        let (a, b, c) = (w[t[0] as usize], w[t[1] as usize], w[t[2] as usize]);
        if a == b || b == c || a == c {
            // collapses in the written (f32) file: `watertight` drops it, its edges count as missing
            continue;
        }
        for i in 0..3 {
            let (a, b) = (w[t[i] as usize], w[t[(i + 1) % 3] as usize]);
            es.push((a.min(b), a.max(b), a < b, f as u32));
        }
    }
    es.sort_unstable();
    let mut n = 0;
    let mut faces = Vec::new();
    let mut i = 0;
    while i < es.len() {
        let mut j = i;
        while j < es.len() && es[j].0 == es[i].0 && es[j].1 == es[i].1 {
            j += 1;
        }
        let fwd = es[i..j].iter().filter(|e| e.2).count();
        if j - i != 2 || fwd != 1 {
            n += 1;
            faces.extend(es[i..j].iter().map(|e| e.3));
        }
        i = j;
    }
    faces.sort_unstable();
    faces.dedup();
    (n, faces)
}

/// What [`resolve_self_crossings`] did (FYM-C3).
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct SelfCrossReport {
    /// crossing face pairs inside one part with at least one seed face, before
    pub pairs_before: usize,
    /// regions (clusters of crossing pairs) found / resolved / left as they were (and why)
    pub regions: usize,
    pub regions_resolved: usize,
    pub regions_failed: BTreeMap<String, usize>,
    /// faces re-triangulated, faces removed (inside the surface), triangles made
    pub faces_cut: usize,
    pub faces_dropped: usize,
    pub faces_new: usize,
    /// triple points made (three faces meeting in one point)
    pub triple_points: usize,
    /// crossing face pairs inside one part with at least one face descended from a seed face, after
    pub pairs_after: usize,
    /// FYM-C3b: resolved regions put back as they were because the result had more boundary or non-manifold edges
    /// (exact position weld) than the input next to them (absent when 0)
    #[serde(skip_serializing_if = "is_zero")]
    pub regions_reverted: usize,
    /// FYM-C3b: the largest soup (faces) a region tried (regions above [`MAX_SOUP_FACES`] fail `soup_too_big`)
    pub max_soup_faces: usize,
}

/// FYM-C3b diagnosis aid: `FYMESHER_SELFCROSS_GUARD=0` gives C3's unguarded arrangement steps (no added-piece count,
/// no put-back, no f32 check, no soup cap). Default on.
fn c3b_guard() -> bool {
    std::env::var("FYMESHER_SELFCROSS_GUARD").map_or(true, |v| v.trim() != "0")
}

/// Crossing face pairs of `m` with at least one face flagged in `seed` (exact edge-against-face signs; faces sharing
/// an edge never count). Sorted (lo, hi) face ids.
pub fn seed_crossing_pairs(m: &TriMesh, seed: &[bool]) -> Vec<(u32, u32)> {
    use rayon::prelude::*;
    let bvh = Bvh::from_parts(m.positions.clone(), m.triangles.clone());
    let pos = &m.positions;
    let tris = &m.triangles;
    let seeds: Vec<u32> = (0..tris.len() as u32).filter(|&f| seed.get(f as usize).copied().unwrap_or(false)).collect();
    let mut pairs: Vec<(u32, u32)> = seeds
        .par_iter()
        .flat_map_iter(|&f| {
            let mut cand = Vec::new();
            let tb = tri_box(pos, tris[f as usize]);
            bvh.query_box(tb.0, tb.1, &mut cand);
            cand.into_iter()
                .filter(|&g| g != f && arrange::faces_cross(pos, tris[f as usize], tris[g as usize]))
                .map(|g| (f.min(g), f.max(g)))
                .collect::<Vec<_>>()
        })
        .collect();
    pairs.par_sort_unstable();
    pairs.dedup();
    pairs
}

/// FYM-C3: resolve the self-crossings of a closed surface around the `seed` faces (the forced fills of
/// `clean close: outer`): the crossing pairs inside one vertex-connected part (crossings of two parts are the union's
/// business, [`outer_skin`]) are grouped into regions (overlapping boxes), every face whose box
/// touches a region's box forms the soup of a local arrangement ([`arrange`]), and the pieces are kept by the union
/// labelling against the winding number of the whole surface (the outer boundary of "winding number > 0", Zhou et al.
/// 2016). A region whose result would not join the surrounding faces as a closed manifold is left as it was (counted
/// in `regions_failed`). Returns the new mesh and one [`ZipFace`] per face (`None` when nothing changed).
pub fn resolve_self_crossings(m: &TriMesh, seed: &[bool]) -> (Option<(TriMesh, Vec<ZipFace>)>, SelfCrossReport) {
    let mut rep = SelfCrossReport::default();
    // only crossings inside one (vertex-connected) part: two parts that cross are `skin.outer`'s union
    let (lab, _) = crate::edges::face_components_by_vertex(&m.triangles, m.n_verts(), |_| true);
    let pairs: Vec<(u32, u32)> =
        seed_crossing_pairs(m, seed).into_iter().filter(|&(a, b)| lab[a as usize] == lab[b as usize]).collect();
    rep.pairs_before = pairs.len();
    if pairs.is_empty() {
        return (None, rep);
    }
    let diag = m.bbox_diag().max(f64::MIN_POSITIVE);
    let g = 1e-4 * diag;
    let grow = |b: (V3, V3)| ([b.0[0] - g, b.0[1] - g, b.0[2] - g], [b.1[0] + g, b.1[1] + g, b.1[2] + g]);
    let pos0 = &m.positions;
    let tris = &m.triangles;
    // regions: pairs whose grown boxes overlap
    let pboxes: Vec<(V3, V3)> = pairs
        .iter()
        .map(|&(a, b)| {
            let (ba, bb) = (tri_box(pos0, tris[a as usize]), tri_box(pos0, tris[b as usize]));
            grow(([ba.0[0].min(bb.0[0]), ba.0[1].min(bb.0[1]), ba.0[2].min(bb.0[2])], [ba.1[0].max(bb.1[0]), ba.1[1].max(bb.1[1]), ba.1[2].max(bb.1[2])]))
        })
        .collect();
    let pb = Bvh::from_segments(&pboxes.iter().map(|b| (b.0, b.1)).collect::<Vec<_>>());
    let mut dsu = Dsu::new(pairs.len());
    let mut cand = Vec::new();
    for (i, b) in pboxes.iter().enumerate() {
        pb.query_box(b.0, b.1, &mut cand);
        for &j in &cand {
            if boxes_overlap(b, &pboxes[j as usize]) {
                dsu.union(i as u32, j);
            }
        }
    }
    let mut regions: BTreeMap<u32, (V3, V3)> = BTreeMap::new();
    for (i, b) in pboxes.iter().enumerate() {
        let r = dsu.find(i as u32);
        let e = regions.entry(r).or_insert(*b);
        for k in 0..3 {
            e.0[k] = e.0[k].min(b.0[k]);
            e.1[k] = e.1[k].max(b.1[k]);
        }
    }
    rep.regions = regions.len();
    // vertex -> faces (closure checks against the faces around a region)
    let nv = pos0.len();
    let mut off = vec![0u32; nv + 1];
    for t in tris {
        for &v in t {
            off[v as usize + 1] += 1;
        }
    }
    for i in 0..nv {
        off[i + 1] += off[i];
    }
    let mut fill = off.clone();
    let mut vf = vec![0u32; off[nv] as usize];
    for (f, t) in tris.iter().enumerate() {
        for &v in t {
            vf[fill[v as usize] as usize] = f as u32;
            fill[v as usize] += 1;
        }
    }
    let fbvh = Bvh::from_parts(pos0.clone(), tris.clone());
    let mut pos: Vec<V3> = pos0.clone();
    let mut removed = vec![false; tris.len()];
    let mut added: Vec<SFace> = Vec::new();
    let mut taken = vec![false; tris.len()];
    // FYM-C3b: per resolved region its soup and its pieces (a region can be put back), and the directed edges of
    // every piece added so far (the closure check of later regions)
    let mut reg_cand: Vec<Vec<u32>> = Vec::new();
    let mut added_reg: Vec<u32> = Vec::new();
    let mut added_dir: HashMap<(u32, u32), i32> = HashMap::new();
    // diagnosis aid: `FYMESHER_SELFCROSS_GUARD=0` gives C3's unguarded result (no added-piece count, no put-back)
    let c3b_guard = c3b_guard();
    let no_dir: HashMap<(u32, u32), i32> = HashMap::new();
    for (_, rb0) in regions {
        crate::progress::checkpoint();
        // a region whose result does not close (a layer that crosses the region's border is labelled differently
        // inside it) is tried again with a bigger box
        let ext = (0..3).map(|k| rb0.1[k] - rb0.0[k]).fold(g, f64::max);
        let mut last = "";
        let mut done = false;
        for grow_by in [0.0, 1.0, 4.0] {
            let gg = grow_by * ext;
            let rb = ([rb0.0[0] - gg, rb0.0[1] - gg, rb0.0[2] - gg], [rb0.1[0] + gg, rb0.1[1] + gg, rb0.1[2] + gg]);
            fbvh.query_box(rb.0, rb.1, &mut cand);
            if cand.iter().any(|&f| taken[f as usize]) {
                last = "overlaps_other_region";
                break;
            }
            rep.max_soup_faces = rep.max_soup_faces.max(cand.len());
            if c3b_guard && cand.len() > MAX_SOUP_FACES {
                last = "soup_too_big";
                break;
            }
            let base = pos.len();
            match try_region(&mut pos, tris, &cand, &removed, &vf, &off, nv, if c3b_guard { &added_dir } else { &no_dir }) {
                Ok((kept, faces_cut, dropped, triple_points)) => {
                    rep.regions_resolved += 1;
                    rep.triple_points += triple_points;
                    rep.faces_cut += faces_cut;
                    rep.faces_dropped += dropped;
                    rep.faces_new += kept.iter().filter(|f| f.orig.is_none()).count();
                    for &f in &cand {
                        taken[f as usize] = true;
                        removed[f as usize] = true;
                    }
                    for f in &kept {
                        for i in 0..3 {
                            *added_dir.entry((f.v[i], f.v[(i + 1) % 3])).or_insert(0) += 1;
                        }
                    }
                    added_reg.extend(std::iter::repeat_n(reg_cand.len() as u32, kept.len()));
                    reg_cand.push(cand.clone());
                    added.extend(kept);
                    done = true;
                    break;
                }
                Err(r) => {
                    pos.truncate(base);
                    last = r;
                }
            }
        }
        if !done {
            *rep.regions_failed.entry(last.into()).or_insert(0) += 1;
        }
    }
    drop(added_dir);
    if rep.regions_resolved == 0 {
        rep.pairs_after = rep.pairs_before;
        return (None, rep);
    }
    // FYM-C3b guard: the result must not have more boundary / non-manifold edges (exact position weld) than the
    // input; regions next to such an edge are put back as they were (at most 4 rounds; then nothing is changed)
    let d_in = pos_defect_faces(pos0, tris).0;
    let mut active = vec![true; reg_cand.len()];
    let mut ok = false;
    let mut out_t: Vec<[u32; 3]> = Vec::new();
    let mut out_z: Vec<ZipFace> = Vec::new();
    for _round in 0..4 {
        let mut rem = vec![false; tris.len()];
        for (r, c) in reg_cand.iter().enumerate() {
            if active[r] {
                for &f in c {
                    rem[f as usize] = true;
                }
            }
        }
        out_t = Vec::with_capacity(tris.len() + added.len());
        out_z = Vec::with_capacity(tris.len() + added.len());
        let mut out_reg: Vec<u32> = Vec::with_capacity(tris.len() + added.len());
        for (f, t) in tris.iter().enumerate() {
            if !rem[f] {
                out_t.push(*t);
                out_z.push(ZipFace { src: f as u32, bary: IDENT });
                out_reg.push(u32::MAX);
            }
        }
        for (f, &r) in added.iter().zip(&added_reg) {
            if active[r as usize] {
                out_t.push(f.v);
                out_z.push(f.src);
                out_reg.push(r);
            }
        }
        let (d_out, bad_faces) = pos_defect_faces(&pos, &out_t);
        if d_out <= d_in || !c3b_guard {
            ok = true;
            break;
        }
        let mut hit = false;
        for f in bad_faces {
            let r = out_reg[f as usize];
            if r != u32::MAX && active[r as usize] {
                active[r as usize] = false;
                rep.regions_reverted += 1;
                hit = true;
            }
        }
        if !hit {
            break;
        }
    }
    let n_active = active.iter().filter(|x| **x).count();
    if !ok || n_active == 0 {
        rep.regions_reverted = reg_cand.len();
        rep.regions_resolved = 0;
        rep.pairs_after = rep.pairs_before;
        return (None, rep);
    }
    rep.regions_resolved = n_active;
    let mut out = TriMesh::new(pos, out_t);
    // drop unreferenced vertices only past the input's (input vertex ids stay valid for callers)
    let used: Vec<bool> = {
        let mut u = vec![false; out.n_verts()];
        for t in &out.triangles {
            for &v in t {
                u[v as usize] = true;
            }
        }
        u
    };
    if used[nv..].iter().any(|x| !*x) {
        let mut remap = vec![u32::MAX; out.n_verts()];
        let mut np: Vec<V3> = out.positions[..nv].to_vec();
        for (i, r) in remap.iter_mut().enumerate().take(nv) {
            *r = i as u32;
        }
        for v in nv..out.n_verts() {
            if used[v] {
                remap[v] = np.len() as u32;
                np.push(out.positions[v]);
            }
        }
        let nt = out.triangles.iter().map(|t| [remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]]).collect();
        out = TriMesh::new(np, nt);
    }
    let seed_after: Vec<bool> = out_z.iter().map(|z| seed.get(z.src as usize).copied().unwrap_or(false)).collect();
    let (lab2, _) = crate::edges::face_components_by_vertex(&out.triangles, out.n_verts(), |_| true);
    rep.pairs_after =
        seed_crossing_pairs(&out, &seed_after).into_iter().filter(|&(a, b)| lab2[a as usize] == lab2[b as usize]).count();
    (Some((out, out_z)), rep)
}

#[cfg(test)]
mod c3b_tests {
    use super::*;
    use crate::primitives::icosphere;

    /// FYM-POLISH18-skin2: a face that names a missing vertex is an `Invalid` error on both vertex-id paths, not an index panic
    /// in the weld / component pass (the `pub` entry point is reachable without `io::validate`).
    #[test]
    fn polish18_outer_skin_rejects_out_of_range_face_indices() {
        let pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let m = TriMesh::new(pos, vec![[0, 1, 9]]);
        for keep in [false, true] {
            let p = SkinParams { keep_vertex_ids: keep, ..Default::default() };
            let r = outer_skin(&m, &p);
            assert!(matches!(r, Err(crate::Error::Invalid(_))), "keep_vertex_ids={keep}");
        }
    }

    /// FYM-C3b (kills mutant M2 "the union label ignores the inside winding"): a positive sphere A and an INVERTED
    /// sphere B that crosses it. Over the winding number A + B the region "winding > 0" is A minus B; its boundary is
    /// A's pieces outside B and B's pieces inside A. The pieces of B outside A (winding -1 on their normal side, 0
    /// behind) and of A inside B (-1 / 0) have "outside" < 1/2 too but must be dropped: only the inside test does it.
    #[test]
    fn c3b_union_label_uses_the_inside_winding() {
        let a = icosphere(1.0, 2);
        let mut b = icosphere(0.6, 2);
        for p in &mut b.positions {
            *p = [p[0] + 0.9, p[1] + 0.0517, p[2] + 0.0331];
        }
        for t in &mut b.triangles {
            t.swap(1, 2);
        }
        let mut pos = a.positions.clone();
        let off = pos.len() as u32;
        pos.extend_from_slice(&b.positions);
        let at: Vec<[u32; 3]> = a.triangles.clone();
        let bt: Vec<[u32; 3]> = b.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]).collect();
        let soup: Vec<SFace> = at
            .iter()
            .chain(&bt)
            .enumerate()
            .map(|(f, &v)| SFace { v, src: ZipFace { src: f as u32, bary: IDENT }, orig: Some(f as u32) })
            .collect();
        let arr = arrange::arrange(&mut pos, &soup).unwrap();
        assert!(arr.points > 0);
        let p: &[V3] = &pos;
        let wn = |x: V3| arrange::winding_par(p, &at, x) + arrange::winding_par(p, &bt, x);
        let keep = arrange::label(p, &arr.pieces, &arr.curve, &wn);
        let kept: Vec<SFace> = arr.pieces.iter().zip(&keep).filter(|x| *x.1).map(|x| *x.0).collect();
        assert!(closed_oriented(&kept), "A minus B must be one closed oriented surface");
        let (va, vb) = (signed_volume(&pos, &soup[..at.len()]), -signed_volume(&pos, &soup[at.len()..]));
        let vk = signed_volume(&pos, &kept);
        assert!(vk > va - vb && vk < va, "{vk} not in ({}, {va})", va - vb);
    }

    fn tetra(o: V3, s: f64) -> (Vec<V3>, Vec<[u32; 3]>) {
        let p = vec![o, [o[0] + s, o[1], o[2]], [o[0], o[1] + s, o[2]], [o[0], o[1], o[2] + s]];
        (p, vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    }

    /// FYM-C3b regression (C3's 4-face edge on the owner's reference): two closed tetrahedra whose vertices differ
    /// by 1e-12 along one edge are two separate closed solids in f64, but the written file (f32) welds them along
    /// that edge (four faces). The guard's defect count must use the weld of the written file.
    #[test]
    fn c3b_defects_count_the_written_f32_weld() {
        let (mut pos, mut tris) = tetra([0.25, 0.5, 0.75], 0.5);
        let (p2, t2) = tetra([0.25, 0.5, 0.75], 0.5);
        // the second tetra is the first turned half way about the line of its edge v0-v1 (y = 0.5, z = 0.75): the two
        // touch only along that edge (offset by 1e-12 so the f64 bits differ)
        let off = pos.len() as u32;
        for (i, q) in p2.iter().enumerate() {
            let mut q = [q[0], 1.0 - q[1], 1.5 - q[2]];
            if i < 2 {
                q[2] += 1e-12;
            }
            pos.push(q);
        }
        tris.extend(t2.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
        assert_eq!(pos_defect_faces(&pos, &tris[..4]).0, 0, "one tetra is closed");
        let (n, faces) = pos_defect_faces(&pos, &tris);
        assert_eq!(n, 1, "the shared edge has four faces in the written file");
        assert_eq!(faces.len(), 4);
        // the same view as `watertight` (which the owner's rule is checked with)
        let s = crate::watertight::topo_summary(&TriMesh::new(pos.clone(), tris.clone()));
        assert_eq!(s.nonmanifold_edges, 1, "{s:?}");
    }

    /// FYM-C3b: a vertex an arrangement makes within f32 rounding of another vertex is caught (the arrangement result
    /// is refused); one an f32 step away is not.
    #[test]
    fn c3b_f32_collapse_catches_only_new_vertices_on_an_old_f32_position() {
        let mut pos: Vec<V3> = vec![[0.3, 0.2, 0.1], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let new_from = pos.len();
        pos.push([0.3 + 1e-12, 0.2, 0.1]);
        pos.push([0.3 + 1e-3, 0.2, 0.1]);
        assert!(f32_collapse(&pos, [[0u32, 1, 2], [3, 1, 2]].into_iter(), new_from));
        assert!(!f32_collapse(&pos, [[0u32, 1, 2], [4, 1, 2]].into_iter(), new_from));
        // two old vertices on one f32 position are not this step's business
        assert!(!f32_collapse(&pos, [[0u32, 1, 2], [3, 1, 2]].into_iter(), 4));
    }
}
