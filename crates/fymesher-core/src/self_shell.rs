//! FYM-GM3: `skin.self_shell`: remove the HIDDEN inner layer of a SELF OFFSET SHELL and close the rim where the two
//! layers met.
//!
//! The case (measured on generated bowls, docs/status/FYM-GM3.md): ONE closed component whose wall is two thin slabs
//! (each slab = two anti-parallel sides a fraction of an edge apart) with a narrow gap between them that is open only
//! at the rim. `skin.outer` works on component PAIRS and never looks inside one component; `clean.t210` drops the
//! hidden gap faces, but the drop opens the mesh at two rim loops, so `keep_closed` puts the whole wall back. This step
//! removes the gap faces and BRIDGES the two rim loops with a strip of triangles (greedy shortest-diagonal contour
//! tiling: Christiansen and Sederberg 1978; the optimal form is Fuchs, Kedem and Uselton 1977), so the wall becomes ONE
//! solid slab and the mesh stays closed.
//!
//! Which faces go:
//! - HIDDEN: visibility score 0 over the default 64 view directions ([`crate::visibility`]), in a CLOSED,
//!   edge-manifold, consistently oriented component; edge-connected hidden faces form a REGION;
//! - a region is a SELF OFFSET LAYER when at least `SELF_MIN_COVERAGE` (half) of its area is THIN SELF LAYER (the
//!   layers measure's self-row rule, FYM-DG2, [`crate::diagnose::layers`]): one of the face's two normal rays first
//!   hits the SAME component within `OFFSET_MAX_REL_GAP` x the component's bbox diagonal, normals within 45 degrees
//!   of (anti-)parallel. The narrow band where the two layers join need not be thin itself.
//!
//! Such regions are removed only when (a) the region holds at least `min_region_share` of its
//! component's area, (b) every boundary loop the removal opens can be paired with another loop of the same component
//! at a mean distance of at most `max_bridge_rel` x the component's bbox diagonal, and (c) after bridging the
//! component is again closed, edge-manifold and consistently oriented and the bridge strip crosses no other face of
//! the component. Otherwise the component is left UNCHANGED and the reason is counted (`refused`). Before the loops
//! are traced, an accepted region grows over the gap faces that FACE it (front ray hits the same component's thin
//! layer head-on), so the loops sit at the rim opening, and kept pieces cut off by the removal that are small next to
//! it (islands) go with it.
//!
//! What this does NOT tell apart (stated, not hidden): a deliberately modelled hollow double wall (a vacuum flask's
//! gap) whose gap is hidden is filled the same way (the outside looks the same, the hidden gap is gone). A thin
//! wall whose both sides can be seen (a bowl, a vase, a lens) has no hidden thin faces and is never changed.

use crate::bvh::Bvh;
use crate::diagnose::layers::{face_side_hits, thin_self, LOOSE_COS, OFFSET_MAX_REL_GAP, SELF_MIN_COVERAGE};
use crate::math::*;
use crate::zip::ZipFace;
use crate::{Result, TriMesh};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

/// A kept piece cut off by the removal (not the largest) goes with the removed layer when its area is below this
/// share of the removed area.
const ISLAND_SHARE: f64 = 0.05;

const IDENT: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Parameters of [`self_shell`].
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct SelfShellParams {
    /// A hidden thin region is removed only when it holds at least this share of its component's area.
    pub min_region_share: f64,
    /// Rim loops are paired when their mean nearest-vertex distance is at most this x the component's bbox diagonal.
    pub max_bridge_rel: f64,
    /// Rim loops per component above this: refused (the region is not a clean two-layer wall).
    pub max_loops: usize,
    /// FYM-GM4 (opt-in, default false): decide REGION by region instead of component by component. Accepted regions are
    /// taken largest first; each one is removed and its rim closed on its own (bridge when its loops pair, else every
    /// loop capped by a centroid fan), checked (closed, oriented, no new face crossing another face of the component)
    /// and kept, or that region alone is left as it was. Not written when false (default bytes).
    #[serde(skip_serializing_if = "is_false")]
    pub per_region: bool,
    /// FYM-GM4 (opt-in, default 0 = off): after the step, edge-connected components whose area is below this share of
    /// the mesh's area are removed (never the largest): the debris class of `diagnose` (area share < 1e-3), and
    /// (FYM-GM4b) only when buried in the largest component (see `drop_debris`). Not written when 0 (default bytes).
    #[serde(skip_serializing_if = "is_zero")]
    pub drop_debris_below: f64,
    /// FYM-GM4c (opt-in, default 0 = off; acts only with `drop_debris_below`): a debris-sized component that is NOT
    /// buried is dropped too when it can hardly be SEEN: the share of its area on faces seen from at least one of the
    /// default 64 view directions of [`crate::visibility::face_visibility`] (rays cast against the whole mesh) is
    /// below this value, e.g. a crumb left in a closed fold behind the body. A small part outside the body (an eye, a
    /// button: about half its area seen) stays. Not written when 0 (default bytes).
    #[serde(skip_serializing_if = "is_zero")]
    pub drop_hidden_debris: f64,
    /// FYM-GM4d (opt-in, default false; acts only with `per_region`): when a region's bridge AND its centroid fans are
    /// both refused, every rim loop of at most [`FILL_LOOP_MAX`] vertices (split by chords into pieces of at most
    /// [`FILL_DP_MAX`]) is filled by a minimum-weight triangulation without new vertices (Liepa 2003 section 3 weight: the worst dihedral, then the area; Barequet and Sharir 1995;
    /// the form of the clean seal's `liepa_dp`), every face turned to the loop's Newell normal. The fill is kept only
    /// when, on top of the fan's checks (closed, oriented, no crossing of a face it shares no vertex with) and the
    /// closure area guard, the kept surface is ONE piece (loops on two pieces are holes within holes: refused),
    /// no new face crosses or folds onto a face it shares a vertex or an edge with, and the closed component has a
    /// positive volume. Refusals read `bridge_<why>+cap_<why>+fill_<why>`. FYM-GM4f: with this key on, the bridge and
    /// the fan are judged by the same guard as the fill (`guarded_check`: positive face areas, disk vertex links, one
    /// piece, no crossing of adjacent faces, a stable positive volume, no crossing of ANY other retained face of the
    /// mesh). Not written when false (default bytes).
    #[serde(skip_serializing_if = "is_false")]
    pub min_weight_fill: bool,
}

fn is_false(b: &bool) -> bool {
    !*b
}

fn is_zero(x: &f64) -> bool {
    *x == 0.0
}

impl Default for SelfShellParams {
    fn default() -> Self {
        SelfShellParams {
            min_region_share: 0.01,
            max_bridge_rel: 5.0 * OFFSET_MAX_REL_GAP,
            max_loops: 64,
            per_region: false,
            drop_debris_below: 0.0,
            drop_hidden_debris: 0.0,
            min_weight_fill: false,
        }
    }
}

impl SelfShellParams {
    /// Range checks.
    pub fn validate(&self, who: &str) -> Result<()> {
        let bad = |m: String| Err(crate::Error::Invalid(format!("{who}: params: {m}")));
        if !(self.min_region_share.is_finite() && (0.0..=1.0).contains(&self.min_region_share)) {
            return bad(format!("min_region_share must be in [0, 1], got {}", self.min_region_share));
        }
        if !(self.max_bridge_rel.is_finite() && self.max_bridge_rel > 0.0 && self.max_bridge_rel <= 0.5) {
            return bad(format!("max_bridge_rel must be in (0, 0.5], got {}", self.max_bridge_rel));
        }
        if !(2..=10_000).contains(&self.max_loops) {
            return bad(format!("max_loops must be in 2..=10000, got {}", self.max_loops));
        }
        if !(self.drop_debris_below.is_finite() && (0.0..=0.5).contains(&self.drop_debris_below)) {
            return bad(format!("drop_debris_below must be in [0, 0.5], got {}", self.drop_debris_below));
        }
        if !(self.drop_hidden_debris.is_finite() && (0.0..=1.0).contains(&self.drop_hidden_debris)) {
            return bad(format!("drop_hidden_debris must be in [0, 1], got {}", self.drop_hidden_debris));
        }
        Ok(())
    }
}

/// Report of [`self_shell`].
#[derive(Clone, Debug, Default, Serialize)]
pub struct SelfShellReport {
    pub components: usize,
    pub closed_components: usize,
    /// faces with a thin self layer (layers measure) in closed components
    pub thin_self_faces: usize,
    /// of those, hidden (visibility score 0)
    pub hidden_thin_faces: usize,
    pub regions: usize,
    pub regions_removed: usize,
    pub components_changed: usize,
    pub faces_removed: usize,
    /// faces added to the removed layers by the growth over facing gap faces
    pub grown_faces: usize,
    /// kept pieces cut off inside the removed layer (removed with it; counted per tried component)
    pub island_faces: usize,
    pub bridge_faces: usize,
    pub loops_bridged: usize,
    /// components left unchanged, by reason
    pub refused: BTreeMap<String, usize>,
    pub visibility_run: bool,
    pub watertight_in: bool,
    pub watertight_out: bool,
    pub seconds_layers: f64,
    pub seconds_visibility: f64,
    /// FYM-GM4 `per_region`: regions closed by a bridge / by centroid-fan caps, regions left as they were by reason
    #[serde(skip_serializing_if = "is_zero_u")]
    pub regions_bridged: usize,
    #[serde(skip_serializing_if = "is_zero_u")]
    pub regions_capped: usize,
    #[serde(skip_serializing_if = "is_zero_u")]
    pub cap_faces: usize,
    /// FYM-GM4d `min_weight_fill`: regions closed by min-weight fills of their rim loops, and the faces added
    #[serde(skip_serializing_if = "is_zero_u")]
    pub regions_filled: usize,
    #[serde(skip_serializing_if = "is_zero_u")]
    pub fill_faces: usize,
    /// FYM-GM4d: the regions whose fill was refused (at most 32): reason, vertices and flatness of each rim loop
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub fill_refusals: Vec<FillRefusal>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub regions_refused: BTreeMap<String, usize>,
    /// FYM-GM4 `drop_debris_below`: components and faces removed as debris
    #[serde(skip_serializing_if = "is_zero_u")]
    pub debris_components_dropped: usize,
    #[serde(skip_serializing_if = "is_zero_u")]
    pub debris_faces_dropped: usize,
    /// FYM-GM4b: debris-sized components kept because they are not buried in the largest component (can be seen)
    #[serde(skip_serializing_if = "is_zero_u")]
    pub debris_components_kept_visible: usize,
    /// FYM-GM4c `drop_hidden_debris`: of the dropped debris components, those dropped because they can hardly be seen
    /// (not buried); they are also counted in `debris_components_dropped`
    #[serde(skip_serializing_if = "is_zero_u")]
    pub debris_components_dropped_hidden: usize,
}

/// FYM-GM4d: a per_region unit whose `min_weight_fill` was refused.
#[derive(Clone, Debug, Default, Serialize)]
pub struct FillRefusal {
    /// the refusal reason (`bridge_<why>+cap_<why>+fill_<why>`)
    pub why: String,
    /// vertices per rim loop
    pub loop_vertices: Vec<usize>,
    /// per rim loop: |vector area| / (perimeter^2 / 4 pi): 1 for a flat circle, near 0 for a loop that wraps around
    pub loop_flatness: Vec<f64>,
}

fn is_zero_u(x: &usize) -> bool {
    *x == 0
}

/// Adds one ACCEPTED component's grown/island face counts to the report (refused components add nothing).
fn commit_component_counts(rep: &mut SelfShellReport, grown: usize, island: usize) {
    rep.grown_faces += grown;
    rep.island_faces += island;
}

fn ekey(a: u32, b: u32) -> u64 {
    crate::edges::key(a, b)
}

/// Directed-edge check of a face set: every undirected edge used exactly twice, once in each direction.
fn closed_oriented(tris: &[[u32; 3]]) -> bool {
    let mut d: HashMap<(u32, u32), u32> = HashMap::with_capacity(tris.len() * 3);
    for t in tris {
        for i in 0..3 {
            *d.entry((t[i], t[(i + 1) % 3])).or_insert(0) += 1;
        }
    }
    d.iter().all(|(&(a, b), &c)| c == 1 && d.get(&(b, a)) == Some(&1))
}

/// Boundary loops of `kept` (directed edges of kept faces whose twin is not kept), each as a vertex cycle in the kept
/// faces' edge direction. At a vertex with several boundary edges (two loops touching, a pinch) the next edge is
/// found by turning around the vertex through the kept faces, so every loop is a proper boundary cycle. `None` when a
/// directed edge belongs to two kept faces (not an oriented manifold) or a walk does not close.
fn boundary_loops(kept: &[[u32; 3]]) -> Option<Vec<Vec<u32>>> {
    let mut face_of: HashMap<(u32, u32), u32> = HashMap::with_capacity(kept.len() * 3);
    for (f, t) in kept.iter().enumerate() {
        for i in 0..3 {
            if face_of.insert((t[i], t[(i + 1) % 3]), f as u32).is_some() {
                return None;
            }
        }
    }
    let mut bnd: Vec<(u32, u32)> = face_of.keys().filter(|&&(a, b)| !face_of.contains_key(&(b, a))).copied().collect();
    bnd.sort_unstable();
    // the boundary edge that follows (u -> v): turn around v through the kept faces
    let next = |u: u32, v: u32| -> Option<(u32, u32)> {
        let (mut a, mut f) = (u, *face_of.get(&(u, v))?);
        for _ in 0..4096 {
            let t = kept[f as usize];
            let i = (0..3).find(|&i| t[i] == a && t[(i + 1) % 3] == v)?;
            let x = t[(i + 2) % 3]; // the face runs a -> v -> x
            match face_of.get(&(x, v)) {
                None => return Some((v, x)),
                Some(&g) => {
                    a = x;
                    f = g;
                }
            }
        }
        None
    };
    let mut used: std::collections::HashSet<(u32, u32)> = std::collections::HashSet::with_capacity(bnd.len());
    let mut loops = Vec::new();
    for &e0 in &bnd {
        if used.contains(&e0) {
            continue;
        }
        let mut lp = Vec::new();
        let mut e = e0;
        for _ in 0..=bnd.len() {
            if !used.insert(e) {
                return None;
            }
            lp.push(e.0);
            e = next(e.0, e.1)?;
            if e == e0 {
                break;
            }
        }
        if e != e0 {
            return None;
        }
        loops.push(lp);
    }
    Some(loops)
}

/// True when a strip face (`all[n_kept..]`) crosses another face of `all` that shares no vertex with it (Moller 1997
/// triangle-triangle test, [`crate::diagnose::tritri`]).
fn strip_intersects(pos: &[V3], all: &[[u32; 3]], n_kept: usize) -> bool {
    let tri = |t: &[u32; 3]| [pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]];
    // component-local copy (the BVH owns its vertices)
    let mut vmap: HashMap<u32, u32> = HashMap::new();
    let mut lp: Vec<V3> = Vec::new();
    let lt: Vec<[u32; 3]> = all
        .iter()
        .map(|t| {
            t.map(|v| {
                *vmap.entry(v).or_insert_with(|| {
                    lp.push(pos[v as usize]);
                    (lp.len() - 1) as u32
                })
            })
        })
        .collect();
    let bvh = Bvh::from_parts(lp, lt);
    let mut cand = Vec::new();
    for t in &all[n_kept..] {
        let v = tri(t);
        let mut lo = v[0];
        let mut hi = v[0];
        for p in &v[1..] {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        bvh.query_box(lo, hi, &mut cand);
        for &g in &cand {
            let u = all[g as usize];
            if u.iter().any(|x| t.contains(x)) {
                continue;
            }
            if crate::diagnose::tritri::tri_tri(v, tri(&u)) {
                return true;
            }
        }
    }
    false
}

/// Mean distance from the vertices of loop `a` to their nearest vertex of loop `b`.
fn loop_mean_dist(pos: &[V3], a: &[u32], b: &[u32]) -> f64 {
    let mut s = 0.0;
    for &u in a {
        let pu = pos[u as usize];
        s += b.iter().map(|&w| dist(pu, pos[w as usize])).fold(f64::INFINITY, f64::min);
    }
    s / a.len().max(1) as f64
}

/// Bridge loop `a` (walked forward) and loop `b` (walked backward) by greedy shortest diagonals; the new faces carry
/// the reversed loop edges, so a closed result is consistently oriented.
fn bridge(pos: &[V3], a: &[u32], b: &[u32]) -> Vec<[u32; 3]> {
    let (n, m) = (a.len(), b.len());
    let pa0 = pos[a[0] as usize];
    let j0 = (0..m).min_by(|&x, &y| dist(pa0, pos[b[x] as usize]).total_cmp(&dist(pa0, pos[b[y] as usize]))).unwrap_or(0);
    let bi = |k: usize| b[(j0 + m - (k % m)) % m]; // k-th vertex of b walking backward from j0
    let ai = |k: usize| a[k % n];
    let (mut i, mut j) = (0usize, 0usize);
    let mut out = Vec::with_capacity(n + m);
    while i < n || j < m {
        let adv_a = if i == n {
            false
        } else if j == m {
            true
        } else {
            dist(pos[ai(i + 1) as usize], pos[bi(j) as usize]) <= dist(pos[ai(i) as usize], pos[bi(j + 1) as usize])
        };
        if adv_a {
            out.push([ai(i + 1), ai(i), bi(j)]);
            i += 1;
        } else {
            out.push([bi(j), bi(j + 1), ai(i)]);
            j += 1;
        }
    }
    out
}

/// See the module documentation. Returns the output mesh, one [`ZipFace`] per output face (kept faces: identity;
/// bridge faces: the kept face across the loop edge they close, its far corner standing in for the other loop's
/// vertex) and the report. When nothing changes, the input is returned as it is.
pub fn self_shell(m: &TriMesh, p: &SelfShellParams) -> Result<(TriMesh, Vec<ZipFace>, SelfShellReport)> {
    let (out, z, mut rep) = self_shell_layers(m, p)?;
    if p.drop_debris_below > 0.0 {
        let (out, z) = drop_debris(out, z, p.drop_debris_below, p.drop_hidden_debris, &mut rep);
        rep.watertight_out = crate::watertight::topo_summary(&out).watertight;
        return Ok((out, z, rep));
    }
    Ok((out, z, rep))
}

/// FYM-GM4 `drop_debris_below`: remove every edge-connected component (vertex-connected, as the rest of this module)
/// whose area is below `share` of the mesh's area, never the largest one, and (FYM-GM4b) only when it is BURIED in the
/// largest one: every sampled vertex (at most [`DEBRIS_SAMPLES`], an even stride over its vertices) has a generalized
/// winding number above 0.5 with respect to the largest component (Jacobson et al. 2013; `skin.outer`'s buried test).
/// A small part that can be seen (an eye, a button: FYM-GM4's eval lost them on two models) stays.
/// FYM-GM4c `drop_hidden_debris` (`max_seen` > 0): a debris component that is not buried is dropped when the share
/// of its area on seen faces ([`crate::visibility::faces_seen_counts`], default view directions, the whole mesh as
/// occluder) is below `max_seen`.
fn drop_debris(m: TriMesh, z: Vec<ZipFace>, share: f64, max_seen: f64, rep: &mut SelfShellReport) -> (TriMesh, Vec<ZipFace>) {
    let nf = m.n_faces();
    if nf == 0 {
        return (m, z);
    }
    let (lab, sizes) = crate::edges::face_components_by_vertex(&m.triangles, m.n_verts(), |_| true);
    let nc = sizes.len();
    if nc < 2 {
        return (m, z);
    }
    let mut ca = vec![0.0f64; nc];
    for (f, t) in m.triangles.iter().enumerate() {
        let (a, b, c) = (m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]);
        ca[lab[f] as usize] += 0.5 * norm(tri_normal_raw(a, b, c));
    }
    let total: f64 = ca.iter().sum();
    let largest = (0..nc).max_by(|&x, &y| ca[x].total_cmp(&ca[y]).then(y.cmp(&x))).unwrap_or(0);
    let mut drop: Vec<bool> = (0..nc).map(|c| c != largest && ca[c] < share * total).collect();
    if drop.iter().any(|&d| d) {
        let body: Vec<[u32; 3]> = m.triangles.iter().enumerate().filter(|(f, _)| lab[*f] as usize == largest).map(|(_, t)| *t).collect();
        let mut verts: Vec<Vec<u32>> = vec![Vec::new(); nc];
        let mut seen = vec![false; m.n_verts()];
        for (f, t) in m.triangles.iter().enumerate() {
            let c = lab[f] as usize;
            if drop[c] {
                for &v in t {
                    if !std::mem::replace(&mut seen[v as usize], true) {
                        verts[c].push(v);
                    }
                }
            }
        }
        let mut not_buried = vec![false; nc];
        for c in 0..nc {
            if !drop[c] {
                continue;
            }
            let vs = &verts[c];
            let step = vs.len().div_ceil(DEBRIS_SAMPLES).max(1);
            let buried = vs.iter().step_by(step).all(|&v| winding_sum(&m.positions, &body, m.positions[v as usize]) > 0.5);
            if !buried {
                drop[c] = false;
                not_buried[c] = true;
            }
        }
        if max_seen > 0.0 && not_buried.iter().any(|&x| x) {
            // one ray pass over the faces of every not-buried candidate (in face order)
            let faces: Vec<u32> = (0..nf as u32).filter(|&f| not_buried[lab[f as usize] as usize]).collect();
            let seen = crate::visibility::faces_seen_counts(&m, &crate::visibility::VisParams::default(), &faces)
                .unwrap_or_else(|_| vec![(1, 1); faces.len()]);
            let mut seen_area = vec![0.0f64; nc];
            for (k, &f) in faces.iter().enumerate() {
                if seen[k] != (0, 0) {
                    let t = m.triangles[f as usize];
                    let (a, b, c) = (m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]);
                    seen_area[lab[f as usize] as usize] += 0.5 * norm(tri_normal_raw(a, b, c));
                }
            }
            for c in 0..nc {
                if not_buried[c] && seen_area[c] < max_seen * ca[c] {
                    drop[c] = true;
                    not_buried[c] = false;
                    rep.debris_components_dropped_hidden += 1;
                }
            }
        }
        rep.debris_components_kept_visible += not_buried.iter().filter(|&&x| x).count();
    }
    let nd = drop.iter().filter(|&&d| d).count();
    if nd == 0 {
        return (m, z);
    }
    rep.debris_components_dropped += nd;
    let mut tris = Vec::with_capacity(nf);
    let mut zz = Vec::with_capacity(nf);
    for (f, t) in m.triangles.iter().enumerate() {
        if drop[lab[f] as usize] {
            rep.debris_faces_dropped += 1;
        } else {
            tris.push(*t);
            zz.push(z[f]);
        }
    }
    let mut out = TriMesh::new(m.positions, tris);
    out.remove_unreferenced();
    (out, zz)
}

/// FYM-GM4b: vertices of a debris component tested for being buried (an even stride over its vertices).
pub const DEBRIS_SAMPLES: usize = 8;

/// Generalized winding number of `p` against `tris` (Jacobson et al. 2013, eq. 6; solid angle by Van Oosterom and
/// Strackee 1983), summed in parallel over fixed chunks and then in chunk order: the same value for any thread count.
fn winding_sum(pos: &[V3], tris: &[[u32; 3]], p: V3) -> f64 {
    const CH: usize = 1 << 16;
    let parts: Vec<f64> = tris
        .par_chunks(CH)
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

fn self_shell_layers(m: &TriMesh, p: &SelfShellParams) -> Result<(TriMesh, Vec<ZipFace>, SelfShellReport)> {
    p.validate("skin.self_shell")?;
    crate::progress::stage("skin.self_shell");
    let identity = || (0..m.n_faces()).map(|f| ZipFace { src: f as u32, bary: IDENT }).collect::<Vec<_>>();
    let mut rep = SelfShellReport { watertight_in: crate::watertight::topo_summary(m).watertight, ..Default::default() };
    rep.watertight_out = rep.watertight_in;
    if m.n_faces() == 0 {
        return Ok((m.clone(), identity(), rep));
    }
    // exact position weld (bits), faces and their order kept
    let mut ids: HashMap<[u64; 3], u32> = HashMap::with_capacity(m.n_verts());
    let mut pos: Vec<V3> = Vec::with_capacity(m.n_verts());
    let remap: Vec<u32> = m
        .positions
        .iter()
        .map(|q| {
            *ids.entry([q[0].to_bits(), q[1].to_bits(), q[2].to_bits()]).or_insert_with(|| {
                pos.push(*q);
                (pos.len() - 1) as u32
            })
        })
        .collect();
    drop(ids);
    let tris: Vec<[u32; 3]> = m.triangles.iter().map(|t| [remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]]).collect();
    drop(remap);
    let nf = tris.len();
    let (lab, sizes) = crate::edges::face_components_by_vertex(&tris, pos.len(), |_| true);
    let nc = sizes.len();
    rep.components = nc;
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); nc];
    for (f, &l) in lab.iter().enumerate() {
        members[l as usize].push(f as u32);
    }
    let closed: Vec<bool> = members.par_iter().map(|fs| closed_oriented(&fs.iter().map(|&f| tris[f as usize]).collect::<Vec<_>>())).collect();
    rep.closed_components = closed.iter().filter(|&&c| c).count();
    if rep.closed_components == 0 {
        rep.refused.insert("no_closed_component".into(), 1);
        return Ok((m.clone(), identity(), rep));
    }
    let mut lo = vec![[f64::INFINITY; 3]; nc];
    let mut hi = vec![[f64::NEG_INFINITY; 3]; nc];
    for (f, t) in tris.iter().enumerate() {
        let c = lab[f] as usize;
        for &v in t {
            for k in 0..3 {
                lo[c][k] = lo[c][k].min(pos[v as usize][k]);
                hi[c][k] = hi[c][k].max(pos[v as usize][k]);
            }
        }
    }
    let comp_diag: Vec<f64> = (0..nc).map(|c| dist(lo[c], hi[c])).collect();
    let max_cd = comp_diag.iter().cloned().fold(0.0f64, f64::max);
    let diag = m.bbox_diag().max(f64::MIN_POSITIVE);
    // 1. thin self layer per face (the layers measure's two rays; reach = the thin bound of the largest component)
    let t0 = std::time::Instant::now();
    let bvh = Bvh::from_parts(pos.clone(), tris.clone());
    let reach = (OFFSET_MAX_REL_GAP * max_cd).max(1e-12 * diag);
    const CHUNK: usize = 1 << 14;
    let n_chunks = nf.div_ceil(CHUNK);
    let done = std::sync::atomic::AtomicUsize::new(0);
    // per face: bit 0 = THIN SELF LAYER (either ray), bit 1 = FACING (the front ray, along +normal, meets the same
    // component's thin layer turned towards it: the face looks into a narrow gap of its own component)
    let flags: Vec<u8> = (0..n_chunks)
        .into_par_iter()
        .flat_map_iter(|ci| {
            let r = ci * CHUNK..((ci + 1) * CHUNK).min(nf);
            let v: Vec<u8> = r
                .map(|f| {
                    let c = lab[f] as usize;
                    if !closed[c] {
                        return 0;
                    }
                    let Some(fh) = face_side_hits(&bvh, f, reach, diag) else { return 0 };
                    let own = |h: &crate::diagnose::layers::SideHit| lab[h.prim as usize] as usize == c && thin_self(h.gap, h.dt, comp_diag[c]);
                    let mut fl = 0u8;
                    if fh.hits.iter().flatten().any(own) {
                        fl |= 1;
                    }
                    if fh.hits[0].as_ref().is_some_and(|h| own(h) && h.dt <= -LOOSE_COS) {
                        fl |= 2;
                    }
                    fl
                })
                .collect();
            let d = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            crate::progress::tick(d, n_chunks);
            v.into_iter()
        })
        .collect();
    drop(bvh);
    let thin: Vec<bool> = flags.iter().map(|&x| x & 1 != 0).collect();
    rep.thin_self_faces = thin.iter().filter(|&&t| t).count();
    rep.seconds_layers = t0.elapsed().as_secs_f64();
    if rep.thin_self_faces == 0 {
        rep.refused.insert("no_thin_self_layer".into(), 1);
        return Ok((m.clone(), identity(), rep));
    }
    // 2. visibility (default 64 directions); hidden = score 0
    let t1 = std::time::Instant::now();
    let wm = TriMesh::new(pos.clone(), tris.clone());
    let vis = crate::visibility::face_visibility(&wm, &crate::visibility::VisParams::default())?;
    drop(wm);
    rep.visibility_run = true;
    rep.seconds_visibility = t1.elapsed().as_secs_f64();
    crate::progress::stage("skin.self_shell.regions");
    // candidates: hidden faces of closed components that carry a thin self layer somewhere; the THIN test is applied
    // per region below (a hidden region is a self offset layer when most of its area is thin, the layers measure's
    // self-row rule), so the narrow band where the two layers join (not itself thin) goes with them
    let cand: Vec<bool> = (0..nf).map(|f| closed[lab[f] as usize] && vis.score[f] == 0.0).collect();
    drop(vis);
    rep.hidden_thin_faces = (0..nf).filter(|&f| cand[f] && thin[f]).count();
    if rep.hidden_thin_faces == 0 {
        rep.refused.insert("no_hidden_thin_faces".into(), 1);
        return Ok((m.clone(), identity(), rep));
    }
    // 3. edge-connected regions of candidate faces
    let mut first: HashMap<u64, u32> = HashMap::new();
    let mut dsu = crate::edges::Dsu::new(nf);
    for (f, t) in tris.iter().enumerate() {
        if !cand[f] {
            continue;
        }
        for i in 0..3 {
            let k = ekey(t[i], t[(i + 1) % 3]);
            match first.get(&k) {
                Some(&g) => dsu.union(g, f as u32),
                None => {
                    first.insert(k, f as u32);
                }
            }
        }
    }
    drop(first);
    let area = |f: usize| {
        let t = tris[f];
        0.5 * norm(tri_normal_raw(pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]))
    };
    let mut comp_area = vec![0.0f64; nc];
    for f in 0..nf {
        comp_area[lab[f] as usize] += area(f);
    }
    let mut region_area: BTreeMap<u32, (f64, f64)> = BTreeMap::new(); // root -> (area, thin area)
    for f in 0..nf {
        if cand[f] {
            let e = region_area.entry(dsu.find(f as u32)).or_insert((0.0, 0.0));
            e.0 += area(f);
            if thin[f] {
                e.1 += area(f);
            }
        }
    }
    rep.regions = region_area.len();
    let accept = |r: u32, (a, t): (f64, f64)| a >= p.min_region_share * comp_area[lab[r as usize] as usize] && t >= SELF_MIN_COVERAGE * a;
    // accepted regions per component
    let mut remove = vec![false; nf];
    let mut comp_has: Vec<bool> = vec![false; nc];
    for f in 0..nf {
        if cand[f] {
            let r = dsu.find(f as u32);
            let c = lab[f] as usize;
            if accept(r, region_area[&r]) {
                remove[f] = true;
                comp_has[c] = true;
            }
        }
    }
    rep.regions_removed = region_area.iter().filter(|(&r, &at)| accept(r, at)).count();
    drop(cand);
    if p.per_region {
        // FYM-GM4: region by region, largest first (ties: smaller root id)
        let mut region_of = vec![u32::MAX; nf];
        for f in 0..nf {
            if remove[f] {
                region_of[f] = dsu.find(f as u32);
            }
        }
        let mut order: Vec<(u32, f64)> = region_area.iter().filter(|(&r, &at)| accept(r, at)).map(|(&r, &(a, _))| (r, a)).collect();
        order.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
        let order: Vec<u32> = order.into_iter().map(|x| x.0).collect();
        return Ok(per_region(pos, &tris, &lab, &members, &comp_diag, &flags, region_of, &order, p, rep));
    }
    // grow the removed layer over FACING faces (the gap sides near the opening that a few rays saw), so the rim loops
    // sit where the gap opens and lie side by side across it
    let mut grown_by_comp = vec![0usize; nc]; // per component; added to the report only when it is accepted
    {
        let mut e2f: HashMap<u64, Vec<u32>> = HashMap::new();
        for f in 0..nf {
            if remove[f] || flags[f] & 2 != 0 {
                let t = tris[f];
                for i in 0..3 {
                    e2f.entry(ekey(t[i], t[(i + 1) % 3])).or_default().push(f as u32);
                }
            }
        }
        let mut queue: std::collections::VecDeque<u32> = (0..nf as u32).filter(|&f| remove[f as usize]).collect();
        while let Some(f) = queue.pop_front() {
            let t = tris[f as usize];
            for i in 0..3 {
                if let Some(nb) = e2f.get(&ekey(t[i], t[(i + 1) % 3])) {
                    for &g in nb {
                        if !remove[g as usize] && flags[g as usize] & 2 != 0 && lab[g as usize] == lab[f as usize] {
                            remove[g as usize] = true;
                            grown_by_comp[lab[g as usize] as usize] += 1;
                            queue.push_back(g);
                        }
                    }
                }
            }
        }
    }
    // 4. per changed component: open, pair loops, bridge, verify
    let mut new_faces: Vec<(usize, [u32; 3], ZipFace)> = Vec::new(); // (component, face, carry)
    let mut keep = vec![true; nf];
    let todo: Vec<usize> = (0..nc).filter(|&c| comp_has[c]).collect();
    for (k, &c) in todo.iter().enumerate() {
        crate::progress::tick(k, todo.len());
        // islands: edge-connected pieces of kept faces other than the largest, each smaller than ISLAND_SHARE of the
        // removed area, lie inside the removed layer (gap faces a lucky ray saw): they go with it
        let removed_area: f64 = members[c].iter().filter(|&&f| remove[f as usize]).map(|&f| area(f as usize)).sum();
        let mut island_faces_c = 0usize; // reported only if this component is accepted
        {
            let kept0: Vec<u32> = members[c].iter().copied().filter(|&f| !remove[f as usize]).collect();
            let mut e1: HashMap<u64, u32> = HashMap::new();
            let mut kd = crate::edges::Dsu::new(kept0.len());
            for (i, &f) in kept0.iter().enumerate() {
                let t = tris[f as usize];
                for j in 0..3 {
                    let k = ekey(t[j], t[(j + 1) % 3]);
                    match e1.get(&k) {
                        Some(&g) => kd.union(g, i as u32),
                        None => {
                            e1.insert(k, i as u32);
                        }
                    }
                }
            }
            let mut piece_area: BTreeMap<u32, f64> = BTreeMap::new();
            for (i, &f) in kept0.iter().enumerate() {
                *piece_area.entry(kd.find(i as u32)).or_insert(0.0) += area(f as usize);
            }
            let main = piece_area.iter().max_by(|x, y| x.1.total_cmp(y.1).then(y.0.cmp(x.0))).map(|(&r, _)| r);
            for (i, &f) in kept0.iter().enumerate() {
                let r = kd.find(i as u32);
                if Some(r) != main && piece_area[&r] < ISLAND_SHARE * removed_area {
                    remove[f as usize] = true;
                    island_faces_c += 1;
                }
            }
        }
        let kept: Vec<u32> = members[c].iter().copied().filter(|&f| !remove[f as usize]).collect();
        let kept_t: Vec<[u32; 3]> = kept.iter().map(|&f| tris[f as usize]).collect();
        let refuse = |rep: &mut SelfShellReport, why: &str| {
            *rep.refused.entry(why.to_string()).or_insert(0) += 1;
        };
        let Some(loops) = boundary_loops(&kept_t) else {
            refuse(&mut rep, "rim_not_simple_loops");
            continue;
        };
        if loops.len() < 2 || loops.len() > p.max_loops {
            refuse(&mut rep, if loops.len() < 2 { "rim_single_loop" } else { "rim_too_many_loops" });
            continue;
        }
        // mutual best partner by mean nearest-vertex distance (symmetrised)
        let nl = loops.len();
        let mut dm = vec![vec![f64::INFINITY; nl]; nl];
        for a in 0..nl {
            for b in a + 1..nl {
                let d = 0.5 * (loop_mean_dist(&pos, &loops[a], &loops[b]) + loop_mean_dist(&pos, &loops[b], &loops[a]));
                dm[a][b] = d;
                dm[b][a] = d;
            }
        }
        let best: Vec<usize> = (0..nl).map(|a| (0..nl).min_by(|&x, &y| dm[a][x].total_cmp(&dm[a][y]).then(x.cmp(&y))).unwrap_or(a)).collect();
        let bound = p.max_bridge_rel * comp_diag[c];
        let mut ok = true;
        let mut pairs = Vec::new();
        for a in 0..nl {
            let b = best[a];
            if best[b] != a || dm[a][b] > bound {
                ok = false;
                break;
            }
            if a < b {
                pairs.push((a, b));
            }
        }
        if !ok {
            refuse(&mut rep, "rim_loops_unpaired");
            continue;
        }
        // owner face of each directed kept edge (for the carry)
        let mut owner: HashMap<(u32, u32), u32> = HashMap::new();
        for &f in &kept {
            let t = tris[f as usize];
            for i in 0..3 {
                owner.insert((t[i], t[(i + 1) % 3]), f);
            }
        }
        let mut strip: Vec<[u32; 3]> = Vec::new();
        for &(a, b) in &pairs {
            strip.extend(bridge(&pos, &loops[a], &loops[b]));
        }
        if strip.iter().any(|t| t[0] == t[1] || t[1] == t[2] || t[0] == t[2]) {
            refuse(&mut rep, "bridge_degenerate");
            continue;
        }
        let mut all = kept_t.clone();
        all.extend(strip.iter().copied());
        if !closed_oriented(&all) {
            refuse(&mut rep, "bridge_not_closed");
            continue;
        }
        if strip_intersects(&pos, &all, kept_t.len()) {
            refuse(&mut rep, "bridge_self_intersects");
            continue;
        }
        // accepted
        for f in &members[c] {
            if remove[*f as usize] {
                keep[*f as usize] = false;
                rep.faces_removed += 1;
            }
        }
        rep.loops_bridged += 2 * pairs.len();
        commit_component_counts(&mut rep, grown_by_comp[c], island_faces_c);
        rep.components_changed += 1;
        for t in strip {
            // the face across the reversed loop edge (t[0] -> t[1] reversed = t[1] -> t[0] is a kept edge)
            let carry = match owner.get(&(t[1], t[0])) {
                Some(&g) => {
                    let gt = tris[g as usize];
                    let corner = |v: u32| -> [f64; 3] {
                        let mut w = [0.0; 3];
                        match gt.iter().position(|&x| x == v) {
                            Some(i) => w[i] = 1.0,
                            None => {
                                // the far vertex (other loop): the source face's third corner stands in
                                let i = (0..3).find(|&i| gt[i] != t[0] && gt[i] != t[1]).unwrap_or(0);
                                w[i] = 1.0;
                            }
                        }
                        w
                    };
                    ZipFace { src: g, bary: [corner(t[0]), corner(t[1]), corner(t[2])] }
                }
                None => ZipFace { src: members[c][0], bary: IDENT },
            };
            new_faces.push((c, t, carry));
        }
    }
    crate::progress::tick(todo.len(), todo.len().max(1));
    if rep.components_changed == 0 {
        return Ok((m.clone(), identity(), rep));
    }
    let mut out_t: Vec<[u32; 3]> = Vec::with_capacity(nf);
    let mut out_z: Vec<ZipFace> = Vec::with_capacity(nf);
    for (f, t) in tris.iter().enumerate() {
        if keep[f] {
            out_t.push(*t);
            out_z.push(ZipFace { src: f as u32, bary: IDENT });
        }
    }
    rep.bridge_faces = new_faces.len();
    for (_, t, z) in new_faces {
        out_t.push(t);
        out_z.push(z);
    }
    let mut out = TriMesh::new(pos, out_t);
    out.remove_unreferenced();
    rep.watertight_out = crate::watertight::topo_summary(&out).watertight;
    Ok((out, out_z, rep))
}

/// Mutual best partner pairing of rim loops by symmetrised mean nearest-vertex distance (as the component path);
/// `None` when a loop has no mutual partner within `bound`.
/// FYM-GM4b: a per_region closure is kept only when its area is at most this share of the area it removes.
pub const CLOSURE_MAX_AREA_SHARE: f64 = 0.5;

/// FYM-GM4b: [`CLOSURE_MAX_AREA_SHARE`] test of a per_region closure.
fn closure_area_ok(new_area: f64, removed_area: f64) -> bool {
    new_area <= CLOSURE_MAX_AREA_SHARE * removed_area
}

/// FYM-GM4 per_region acceptance of a closure: `new` faces added to `kept` must be non-degenerate, give a closed and
/// consistently oriented surface, and cross no kept face (exact tri-tri).
fn closure_check(pos: &[V3], kept: &[[u32; 3]], new: &[[u32; 3]]) -> std::result::Result<(), &'static str> {
    if new.iter().any(|t| t[0] == t[1] || t[1] == t[2] || t[0] == t[2]) {
        return Err("degenerate");
    }
    let mut all = kept.to_vec();
    all.extend(new.iter().copied());
    if !closed_oriented(&all) {
        return Err("not_closed");
    }
    if strip_intersects(pos, &all, kept.len()) {
        return Err("self_intersects");
    }
    Ok(())
}

/// FYM-GM4d: loops longer than this are not filled by [`min_weight_fill`] (its DP is O(n^3) per loop: 160 = the
/// clean seal's `seal_dp_max` default, about 0.7 M weight evaluations); such a region is refused `fill_loop_too_long`.
pub const FILL_DP_MAX: usize = 160;

/// FYM-GM4d: loops longer than [`FILL_DP_MAX`] (up to this many vertices) are first split by chords (the clean seal's
/// `fill_polygon` rule, without its backtracking: from 64 evenly spaced vertices, the partner n/4..=n/2 steps on with the
/// smallest 3D length per loop step; the best chord splits, both halves recurse), so every DP piece has at most
/// [`FILL_DP_MAX`] vertices; each split leaves pieces of at most 3n/4 + 1 vertices, so the depth stays below 16 and the
/// work is O(n) DP pieces of O(160^3). Longer loops: `fill_loop_too_long`.
pub const FILL_LOOP_MAX: usize = 4096;

/// How a per_region closure closed its rim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Closure {
    Bridge,
    Cap,
    Fill,
}

fn tri_area_of(pos: &[V3], t: [u32; 3]) -> f64 {
    0.5 * norm(tri_normal_raw(pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]))
}

/// [`decide_closure_in`] with no retained faces outside the component (unit tests of one component).
#[cfg(test)]
fn decide_closure(
    pos: &mut Vec<V3>,
    kept_t: &[[u32; 3]],
    loops: &[Vec<u32>],
    bound: f64,
    removed_area: f64,
    fill: bool,
) -> std::result::Result<(Vec<[u32; 3]>, Closure), String> {
    decide_closure_in(pos, kept_t, &[], loops, bound, removed_area, fill)
}

/// FYM-GM4 / GM4b / GM4d / GM4f: the closure of one per_region unit whose removal leaves `kept_t` with the rim `loops`,
/// in the order it is tried: (1) the bridge when the loops pair within `bound`, (2) a centroid fan per loop (adds one
/// vertex per loop to `pos`), (3) only with `fill`: [`fill_loops`]; the first that passes its checks must then pass
/// the area guard ([`closure_area_ok`] against `removed_area`). Without `fill` the checks are [`closure_check`] (the
/// FYM-GM4 default, unchanged); with `fill` (FYM-GM4f) EVERY choice, bridge and fan included, must pass
/// [`guarded_check`] against the component (`kept_t`) and every other retained face (`others`: the other solids and
/// the faces earlier units added). Err = the refusal reason; `pos` is then as before (atomic).
fn decide_closure_in(
    pos: &mut Vec<V3>,
    kept_t: &[[u32; 3]],
    others: &[[u32; 3]],
    loops: &[Vec<u32>],
    bound: f64,
    removed_area: f64,
    fill: bool,
) -> std::result::Result<(Vec<[u32; 3]>, Closure), String> {
    let base0 = pos.len();
    let valid = |pos: &[V3], new: &[[u32; 3]]| if fill { guarded_check(pos, kept_t, others, new) } else { closure_check(pos, kept_t, new) };
    // attempt 1: bridge the paired loops
    let mut chosen: Option<(Vec<[u32; 3]>, Closure)> = None;
    let mut why_bridge = "unpaired";
    if loops.len() >= 2 {
        if let Some(pairs) = pair_loops(pos, loops, bound) {
            let mut strip: Vec<[u32; 3]> = Vec::new();
            for &(a, b) in &pairs {
                strip.extend(bridge(pos, &loops[a], &loops[b]));
            }
            match valid(pos, &strip) {
                Ok(()) => chosen = Some((strip, Closure::Bridge)),
                Err(w) => why_bridge = w,
            }
        }
    } else {
        why_bridge = "single_loop";
    }
    // attempt 2: a centroid fan per loop
    if chosen.is_none() {
        let mut caps: Vec<[u32; 3]> = Vec::new();
        for l in loops {
            let n = l.len() as f64;
            let mut cpt = [0.0; 3];
            for &v in l {
                for (q, x) in cpt.iter_mut().zip(pos[v as usize]) {
                    *q += x / n;
                }
            }
            let cv = pos.len() as u32;
            pos.push(cpt);
            for i in 0..l.len() {
                caps.push([l[(i + 1) % l.len()], l[i], cv]);
            }
        }
        match valid(pos, &caps) {
            Ok(()) => chosen = Some((caps, Closure::Cap)),
            Err(w) => {
                pos.truncate(base0);
                if !fill {
                    return Err(format!("bridge_{why_bridge}+cap_{w}"));
                }
                // attempt 3 (FYM-GM4d, opt-in): min-weight fills, no new vertex
                // FYM-GM4f: the fill's own checks first (their refusal strings as in FYM-GM4d), then the guard
                match fill_loops(pos, kept_t, loops).and_then(|f| guarded_check(&pos[..], kept_t, others, &f).map(|()| f)) {
                    Ok(f) => chosen = Some((f, Closure::Fill)),
                    Err(wf) => return Err(format!("bridge_{why_bridge}+cap_{w}+fill_{wf}")),
                }
            }
        }
    }
    let (new, kind) = chosen.expect("a closure was chosen");
    // FYM-GM4b: the closure must be much smaller than what it replaces (a narrow bridge across a thin gap, a small
    // cap on a well's mouth); a cap about as large as the removed layer only swaps one hidden sheet for another
    // (the owner's hi-res reference: 0.0142 of the area removed, 0.0135 capped, 0.0111 of it hidden again) and
    // adds visible error
    let new_area: f64 = new.iter().map(|&t| tri_area_of(pos, t)).sum();
    if !closure_area_ok(new_area, removed_area) {
        pos.truncate(base0);
        return Err(match kind {
            Closure::Bridge => "bridge_not_smaller",
            Closure::Cap => "cap_not_smaller",
            Closure::Fill => "fill_not_smaller",
        }
        .to_string());
    }
    Ok((new, kind))
}

/// Liepa 2003 weight: (worst dihedral angle, area), compared lexicographically with a 1e-9 rad tolerance on the angle
/// (as the clean seal's `wless`).
#[derive(Clone, Copy)]
struct Wt {
    ang: f64,
    area: f64,
}

fn wt_less(a: Wt, b: Wt) -> bool {
    if (a.ang - b.ang).abs() > 1e-9 {
        a.ang < b.ang
    } else {
        a.area < b.area
    }
}

/// FYM-GM4d: minimum-weight triangulation of the polygon `q` (fill orientation: the new faces run q[i] -> q[i+1]), no
/// new vertices (Liepa 2003 section 3; the O(n^3) DP of Barequet and Sharir 1995; same weight and same recursion as the
/// clean seal's `liepa_dp`). `outer[i]`: the far vertex of the kept face across edge (q[i], q[i+1]); `edges`: undirected
/// edges that exist already (never used as a diagonal). With `nl` (the whole loop's unit Newell normal) every face must
/// face it (cos > 0); `None`: no normal constraint (the clean seal's `seal_free` last attempt for loops that wrap
/// around). None when no such triangulation exists.
fn min_weight_fill(pos: &[V3], q: &[u32], outer: &[Option<u32>], edges: &std::collections::HashSet<u64>, nl: Option<V3>) -> Option<Vec<[u32; 3]>> {
    let n = q.len();
    if n < 3 {
        return None;
    }
    let p = |i: usize| pos[q[i] as usize];
    let tn = |a: V3, b: V3, c: V3| normalize(tri_normal_raw(a, b, c));
    let ang = |n1: V3, n2: V3| dot(n1, n2).clamp(-1.0, 1.0).acos();
    const INF: Wt = Wt { ang: f64::INFINITY, area: f64::INFINITY };
    let idx = |i: usize, k: usize| i * n + k;
    let mut w = vec![INF; n * n];
    let mut lam = vec![u32::MAX; n * n];
    for i in 0..n - 1 {
        w[idx(i, i + 1)] = Wt { ang: 0.0, area: 0.0 };
    }
    let outer_n: Vec<Option<V3>> = (0..n).map(|i| outer[i].map(|o| tn(p((i + 1) % n), p(i), pos[o as usize]))).collect();
    for len in 2..n {
        for i in 0..n - len {
            let k = i + len;
            if !(i == 0 && k == n - 1) && (q[i] == q[k] || edges.contains(&ekey(q[i], q[k]))) {
                continue;
            }
            let mut best = INF;
            let mut bm = u32::MAX;
            for m in i + 1..k {
                let (a, b) = (w[idx(i, m)], w[idx(m, k)]);
                if a.ang.is_infinite() || b.ang.is_infinite() || q[m] == q[i] || q[m] == q[k] {
                    continue;
                }
                let raw = tri_normal_raw(p(i), p(m), p(k));
                let ar = 0.5 * norm(raw);
                if ar < 1e-20 {
                    continue;
                }
                let nt = scale(raw, 0.5 / ar);
                if nl.is_some_and(|nl| dot(nt, nl) <= 0.0) {
                    continue;
                }
                let mut worst = a.ang.max(b.ang);
                let ne1 = if m == i + 1 { outer_n[i] } else { Some(tn(p(i), p(lam[idx(i, m)] as usize), p(m))) };
                let ne2 = if k == m + 1 { outer_n[m] } else { Some(tn(p(m), p(lam[idx(m, k)] as usize), p(k))) };
                for e in [ne1, ne2].into_iter().flatten() {
                    worst = worst.max(ang(nt, e));
                }
                if len == n - 1 {
                    if let Some(e) = outer_n[n - 1] {
                        worst = worst.max(ang(nt, e));
                    }
                }
                let cand = Wt { ang: worst, area: a.area + b.area + ar };
                if wt_less(cand, best) {
                    best = cand;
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

/// FYM-GM4d: [`min_weight_fill`] of `q`, split by chords first while it is longer than [`FILL_DP_MAX`] (see
/// [`FILL_LOOP_MAX`]). `far`: directed kept edge -> far vertex of its face (a chord has none); new edges go into `edges`
/// and, when they were not there, into `journal` (so a failed attempt can be taken back).
fn fill_split(
    pos: &[V3],
    q: &[u32],
    far: &HashMap<(u32, u32), u32>,
    edges: &mut std::collections::HashSet<u64>,
    journal: &mut Vec<u64>,
    nl: Option<V3>,
    depth: usize,
) -> Option<Vec<[u32; 3]>> {
    let n = q.len();
    let mut add = |edges: &mut std::collections::HashSet<u64>, k: u64| {
        if edges.insert(k) {
            journal.push(k);
        }
    };
    if n <= FILL_DP_MAX {
        let outer: Vec<Option<u32>> = (0..n).map(|i| far.get(&(q[(i + 1) % n], q[i])).copied()).collect();
        let f = min_weight_fill(pos, q, &outer, edges, nl)?;
        for t in &f {
            for i in 0..3 {
                add(edges, ekey(t[i], t[(i + 1) % 3]));
            }
        }
        return Some(f);
    }
    if depth >= 32 {
        return None;
    }
    let mut best: Option<(f64, usize, usize)> = None;
    let tries = 64.min(n);
    for s in 0..tries {
        let i = s * n / tries;
        for d in n / 4..=n / 2 {
            let j = (i + d) % n;
            if q[i] == q[j] || edges.contains(&ekey(q[i], q[j])) {
                continue;
            }
            let c = (dist(pos[q[i] as usize], pos[q[j] as usize]) / d.min(n - d) as f64, i.min(j), i.max(j));
            if best.is_none_or(|b| c.0 < b.0 || (c.0 == b.0 && (c.1, c.2) < (b.1, b.2))) {
                best = Some(c);
            }
        }
    }
    let (_, i, j) = best?;
    add(edges, ekey(q[i], q[j]));
    let a: Vec<u32> = q[i..=j].to_vec();
    let b: Vec<u32> = q[j..].iter().chain(q[..=i].iter()).copied().collect();
    let mut fa = fill_split(pos, &a, far, edges, journal, nl, depth + 1)?;
    fa.extend(fill_split(pos, &b, far, edges, journal, nl, depth + 1)?);
    Some(fa)
}

/// FYM-GM4d `min_weight_fill`: fill every rim loop of `kept` by [`min_weight_fill`] and check the result (see
/// [`SelfShellParams::min_weight_fill`]). Err = the reason (`loop_too_long` (> [`FILL_LOOP_MAX`]), `pieces_apart`, `no_triangulation`,
/// `degenerate`, `not_closed`, `self_intersects`, `touching_cross`, `fold`, `volume_not_positive`).
fn fill_loops(pos: &[V3], kept: &[[u32; 3]], loops: &[Vec<u32>]) -> std::result::Result<Vec<[u32; 3]>, &'static str> {
    if loops.iter().any(|l| l.len() > FILL_LOOP_MAX) {
        return Err("loop_too_long");
    }
    if kept.is_empty() {
        return Err("pieces_apart");
    }
    // holes within holes: loops on two kept pieces (a ring's inner loop around a cut-off island) are never filled
    // one by one; only a bridge joins such pieces
    {
        let mut first: HashMap<u64, u32> = HashMap::new();
        let mut d = crate::edges::Dsu::new(kept.len());
        for (f, t) in kept.iter().enumerate() {
            for i in 0..3 {
                match first.get(&ekey(t[i], t[(i + 1) % 3])) {
                    Some(&g) => d.union(g, f as u32),
                    None => {
                        first.insert(ekey(t[i], t[(i + 1) % 3]), f as u32);
                    }
                }
            }
        }
        let r0 = d.find(0);
        if (1..kept.len() as u32).any(|f| d.find(f) != r0) {
            return Err("pieces_apart");
        }
    }
    // only edges between rim vertices matter (the DP's diagonals and the faces across loop edges)
    let on_rim: std::collections::HashSet<u32> = loops.iter().flatten().copied().collect();
    let mut far: HashMap<(u32, u32), u32> = HashMap::new();
    let mut edges: std::collections::HashSet<u64> = std::collections::HashSet::new();
    for t in kept {
        for i in 0..3 {
            let (a, b) = (t[i], t[(i + 1) % 3]);
            if on_rim.contains(&a) && on_rim.contains(&b) {
                far.insert((a, b), t[(i + 2) % 3]);
                edges.insert(ekey(a, b));
            }
        }
    }
    let mut new: Vec<[u32; 3]> = Vec::new();
    for l in loops {
        // fill orientation: the kept faces run l[i] -> l[i+1], the fill the other way; started at the vertex with the
        // smallest position (x, y, z), so the DP's tie-breaks do not depend on the vertex numbering
        let mut q: Vec<u32> = l.iter().rev().copied().collect();
        let s0 = (0..q.len())
            .min_by(|&a, &b| {
                let (pa, pb) = (pos[q[a] as usize], pos[q[b] as usize]);
                pa[0].total_cmp(&pb[0]).then(pa[1].total_cmp(&pb[1])).then(pa[2].total_cmp(&pb[2])).then(a.cmp(&b))
            })
            .unwrap_or(0);
        q.rotate_left(s0);
        let n = q.len();
        let mut nl = [0.0; 3];
        for i in 0..n {
            nl = add(nl, cross(pos[q[i] as usize], pos[q[(i + 1) % n] as usize]));
        }
        let nn = norm(nl);
        // first every face turned to the loop's Newell normal; a loop that wraps around has no such fill: then the
        // DP without the normal constraint (the clean seal's `seal_free` attempt), judged by the same checks below
        let constrained = if nn > 0.0 { Some(scale(nl, 1.0 / nn)) } else { None };
        let mut f = None;
        let tries: Vec<Option<V3>> = if constrained.is_some() { vec![constrained, None] } else { vec![None] };
        for nl in tries {
            if f.is_some() {
                break;
            }
            let mut journal = Vec::new();
            f = fill_split(pos, &q, &far, &mut edges, &mut journal, nl, 0);
            if f.is_none() {
                for k in journal {
                    edges.remove(&k);
                }
            }
        }
        let Some(f) = f else { return Err("no_triangulation") };
        new.extend(f);
    }
    closure_check(pos, kept, &new)?;
    let mut all = kept.to_vec();
    all.extend(new.iter().copied());
    if let Some(w) = adjacent_crossing(pos, &all, kept.len()) {
        return Err(w);
    }
    let vol: f64 = all
        .iter()
        .map(|t| {
            let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
            dot(a, cross(b, c)) / 6.0
        })
        .sum();
    if vol.is_nan() || vol <= 0.0 {
        return Err("volume_not_positive");
    }
    Ok(new)
}

/// Does segment p-q meet triangle t (touching counts)? FYM-GM4h: the exact test [`seg_meets_tri_exact`] OR the
/// legacy floating-point one [`seg_meets_tri_legacy`] (a union, as FYM-GM4g's `may_meet`: never fewer refusals than
/// before; the legacy test alone missed a real crossing, review GPT-GM4gr P1).
///
/// FYM-GM4run: and a third half, [`seg_meets_tri_int`] (the same construction with exact integer signs), whenever a
/// coordinate is off the 2^-340 grid ([`on_exact_grid`]): there robust's adaptive signs can underflow and flip (lane
/// FYM-GM4proof R2: a subnormal kept corner, orient3d -1e-323 for an exact +2^-1076.7, a crossing missed). Still a
/// union, so never fewer refusals than FYM-GM4h; ordinary coordinates (|x| >= 2^-288 or on the grid) never reach it.
/// The guarantee is limited: a conservative union (false refusals stay, e.g. GM4proof R1), exact signs off the grid,
/// robust's adaptive signs on it subject to no overflow; not an exact classification of every finite pair.
fn seg_meets_tri(p: V3, q: V3, t: [V3; 3]) -> bool {
    seg_meets_tri_exact(p, q, t)
        || seg_meets_tri_legacy(p, q, t)
        || (!p.iter().chain(&q).chain(t.iter().flatten()).all(|&x| on_exact_grid(x)) && seg_meets_tri_int(p, q, t))
}

/// FYM-GM4run: is `x` an integer multiple of 2^-340 (or zero, or non-finite: judged elsewhere)? Then every exact
/// term of an orient3d / orient2d of such coordinates (degree <= 3, the adaptive tails included: exact sums and
/// products of them) is a multiple of 2^-1020, and rounding such a value to nearest gives a multiple of 2^-1020 too,
/// which the subnormal range represents exactly: no underflow loss (Shewchuk's no-underflow precondition, robust
/// lib.rs). This rules out UNDERFLOW only: the grid has no upper bound (coordinates scaled by 2^400 pass it while their
/// cubic terms overflow), so on the grid robust's sign is exact only barring overflow. Every f64 with |x| >= 2^-288
/// has ulp >= 2^-340, so ordinary geometry is on the grid and never takes the integer path.
fn on_exact_grid(x: f64) -> bool {
    !x.is_finite() || x == 0.0 || x.abs() >= 2f64.powi(-288) || (x * 2f64.powi(340)).fract() == 0.0
}

/// FYM-GM4run: [`seg_meets_tri_exact`]'s construction with the orientation signs computed exactly on integers
/// ([`exact_int`]: every finite f64 is an integer multiple of 2^-1074). Slow (big integers), so only for coordinates
/// off [`on_exact_grid`].
fn seg_meets_tri_int(p: V3, q: V3, t: [V3; 3]) -> bool {
    seg_meets_tri_by(p, q, t, exact_int::orient3d_sign, exact_int::orient2d_sign)
}

/// FYM-GM4h: exact closed segment p-q / closed triangle t test (touching counts) from the SIGNS of Shewchuk's adaptive
/// exact orientation predicates (crate `robust`, as `skin.rs`; the construction of the exact test helper in
/// tests/voxel.rs): no plane hit is reconstructed. p and q strictly on one side of t's plane: apart. Both on it:
/// coplanar, judged in a projection where t keeps a nonzero exact area (2-D point-in-triangle and segment-segment,
/// closed). Else the plane hit lies on the segment, and it is in the closed triangle exactly when the three signed
/// volumes (p, q, edge) are not of mixed sign. Fails closed (true) on non-finite input and on a zero-area t (exactly
/// collinear or coincident corners). Exact for finite input barring overflow / underflow inside the predicates.
fn seg_meets_tri_exact(p: V3, q: V3, t: [V3; 3]) -> bool {
    let sg = |x: f64| -> i8 {
        if x > 0.0 {
            1
        } else if x < 0.0 {
            -1
        } else {
            0
        }
    };
    let c3 = |x: V3| robust::Coord3D { x: x[0], y: x[1], z: x[2] };
    let c2 = |x: [f64; 2]| robust::Coord { x: x[0], y: x[1] };
    seg_meets_tri_by(p, q, t, |a, b, c, d| sg(robust::orient3d(c3(a), c3(b), c3(c), c3(d))), |a, b, c| sg(robust::orient2d(c2(a), c2(b), c2(c))))
}

/// The construction of [`seg_meets_tri_exact`] for given orientation sign functions (robust's signs of
/// `orient3d(a, b, c, d)` / `orient2d(a, b, c)`, or [`exact_int`]'s, which agree with them where both are exact).
fn seg_meets_tri_by(p: V3, q: V3, t: [V3; 3], o3: impl Fn(V3, V3, V3, V3) -> i8, or2: impl Fn([f64; 2], [f64; 2], [f64; 2]) -> i8) -> bool {
    if !p.iter().chain(&q).chain(t.iter().flatten()).all(|x| x.is_finite()) {
        return true;
    }
    let mixed = |s: [i8; 3]| s.iter().any(|&x| x < 0) && s.iter().any(|&x| x > 0);
    let (o1, o2) = (o3(t[0], t[1], t[2], p), o3(t[0], t[1], t[2], q));
    if o1 * o2 > 0 {
        return false;
    }
    if o1 == 0 && o2 == 0 {
        let pr = |x: V3, k: usize| [x[(k + 1) % 3], x[(k + 2) % 3]];
        let Some(k) = (0..3).find(|&k| or2(pr(t[0], k), pr(t[1], k), pr(t[2], k)) != 0) else {
            return true;
        };
        let (p2, q2, t2) = (pr(p, k), pr(q, k), t.map(|x| pr(x, k)));
        let inside = |x: [f64; 2]| !mixed([or2(t2[0], t2[1], x), or2(t2[1], t2[2], x), or2(t2[2], t2[0], x)]);
        let on = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| (0..2).all(|i| c[i] >= a[i].min(b[i]) && c[i] <= a[i].max(b[i]));
        let seg = |a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]| {
            let (d1, d2, d3, d4) = (or2(a, b, c), or2(a, b, d), or2(c, d, a), or2(c, d, b));
            (d1 * d2 < 0 && d3 * d4 < 0) || (d1 == 0 && on(a, b, c)) || (d2 == 0 && on(a, b, d)) || (d3 == 0 && on(c, d, a)) || (d4 == 0 && on(c, d, b))
        };
        return inside(p2) || inside(q2) || (0..3).any(|i| seg(p2, q2, t2[i], t2[(i + 1) % 3]));
    }
    !mixed([o3(p, q, t[0], t[1]), o3(p, q, t[1], t[2]), o3(p, q, t[2], t[0])])
}

/// FYM-GM4run: exact signs of robust's `orient3d` / `orient2d` determinants for any finite f64 input, on signed big
/// integers (each coordinate x as the integer x * 2^1074; the classic exact-integer evaluation of a polynomial
/// predicate, as exact geometric computation with an arbitrary-precision kernel). A plain reference: no filter, no
/// adaptivity; used only off [`on_exact_grid`]. Non-finite input is not handled here (the caller fails closed first).
mod exact_int {
    use super::V3;
    use std::cmp::Ordering;

    /// sign-magnitude integer, little-endian u32 limbs without high zero limbs (zero = no limbs, not negative)
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(super) struct Z {
        neg: bool,
        mag: Vec<u32>,
    }

    fn trim(m: &mut Vec<u32>) {
        while m.last() == Some(&0) {
            m.pop();
        }
    }

    fn cmp_mag(a: &[u32], b: &[u32]) -> Ordering {
        a.len().cmp(&b.len()).then_with(|| a.iter().rev().cmp(b.iter().rev()))
    }

    fn add_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
        let (mut r, mut c) = (Vec::with_capacity(a.len().max(b.len()) + 1), 0u64);
        for i in 0..a.len().max(b.len()) {
            let s = *a.get(i).unwrap_or(&0) as u64 + *b.get(i).unwrap_or(&0) as u64 + c;
            r.push(s as u32);
            c = s >> 32;
        }
        r.push(c as u32);
        trim(&mut r);
        r
    }

    /// a - b for |a| >= |b|
    fn sub_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
        let (mut r, mut borrow) = (Vec::with_capacity(a.len()), 0i64);
        for (i, &x) in a.iter().enumerate() {
            let mut d = x as i64 - *b.get(i).unwrap_or(&0) as i64 - borrow;
            borrow = (d < 0) as i64;
            d += borrow << 32;
            r.push(d as u32);
        }
        trim(&mut r);
        r
    }

    impl Z {
        /// the finite `x` times 2^1074, exactly
        pub(super) fn from_f64(x: f64) -> Z {
            let b = x.to_bits();
            let (e, f) = (((b >> 52) & 0x7ff) as u32, b & ((1u64 << 52) - 1));
            let (m, shift) = if e == 0 { (f, 0) } else { (f | (1u64 << 52), e - 1) };
            let (limb, bit) = ((shift / 32) as usize, shift % 32);
            let wide = (m as u128) << bit;
            let mut mag = vec![0u32; limb];
            mag.extend([wide as u32, (wide >> 32) as u32, (wide >> 64) as u32, (wide >> 96) as u32]);
            trim(&mut mag);
            Z { neg: x < 0.0 && !mag.is_empty(), mag }
        }

        pub(super) fn signum(&self) -> i8 {
            if self.mag.is_empty() {
                0
            } else if self.neg {
                -1
            } else {
                1
            }
        }

        fn add(&self, o: &Z) -> Z {
            if self.neg == o.neg {
                return Z { neg: self.neg, mag: add_mag(&self.mag, &o.mag) };
            }
            match cmp_mag(&self.mag, &o.mag) {
                Ordering::Equal => Z { neg: false, mag: Vec::new() },
                Ordering::Greater => Z { neg: self.neg, mag: sub_mag(&self.mag, &o.mag) },
                Ordering::Less => Z { neg: o.neg, mag: sub_mag(&o.mag, &self.mag) },
            }
        }

        fn sub(&self, o: &Z) -> Z {
            let m = Z { neg: !o.neg && !o.mag.is_empty(), mag: o.mag.clone() };
            self.add(&m)
        }

        fn mul(&self, o: &Z) -> Z {
            if self.mag.is_empty() || o.mag.is_empty() {
                return Z { neg: false, mag: Vec::new() };
            }
            let mut r = vec![0u32; self.mag.len() + o.mag.len()];
            for (i, &x) in self.mag.iter().enumerate() {
                let mut c = 0u64;
                for (j, &y) in o.mag.iter().enumerate() {
                    let s = r[i + j] as u64 + x as u64 * y as u64 + c;
                    r[i + j] = s as u32;
                    c = s >> 32;
                }
                r[i + o.mag.len()] = c as u32;
            }
            trim(&mut r);
            Z { neg: self.neg != o.neg, mag: r }
        }
    }

    /// sign of robust::orient3d(a, b, c, d) = det[a - d; b - d; c - d], exactly
    pub(super) fn orient3d_sign(a: V3, b: V3, c: V3, d: V3) -> i8 {
        let z = |p: V3| p.map(Z::from_f64);
        let (a, b, c, d) = (z(a), z(b), z(c), z(d));
        let df = |p: &[Z; 3]| [p[0].sub(&d[0]), p[1].sub(&d[1]), p[2].sub(&d[2])];
        let (ad, bd, cd) = (df(&a), df(&b), df(&c));
        let m = |x: &[Z; 3], y: &[Z; 3]| x[0].mul(&y[1]).sub(&x[1].mul(&y[0]));
        ad[2].mul(&m(&bd, &cd)).add(&bd[2].mul(&m(&cd, &ad))).add(&cd[2].mul(&m(&ad, &bd))).signum()
    }

    /// sign of robust::orient2d(a, b, c) = (a - c) x (b - c), exactly
    pub(super) fn orient2d_sign(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> i8 {
        let z = |p: [f64; 2]| p.map(Z::from_f64);
        let (a, b, c) = (z(a), z(b), z(c));
        let (ax, ay, bx, by) = (a[0].sub(&c[0]), a[1].sub(&c[1]), b[0].sub(&c[0]), b[1].sub(&c[1]));
        ax.mul(&by).sub(&ay.mul(&bx)).signum()
    }
}

/// The FYM-GM4d test, unchanged: floating-point plane side signs (`dp`, `dq`), the plane hit RECONSTRUCTED and tested
/// with rounded edge signs; rounded zeros pick the coplanar branch (in the projection where the triangle's normal is
/// largest). Kept only as the second half of [`seg_meets_tri`]'s union.
fn seg_meets_tri_legacy(p: V3, q: V3, t: [V3; 3]) -> bool {
    let n = tri_normal_raw(t[0], t[1], t[2]);
    let (dp, dq) = (dot(n, sub(p, t[0])), dot(n, sub(q, t[0])));
    if (dp > 0.0 && dq > 0.0) || (dp < 0.0 && dq < 0.0) {
        return false;
    }
    if dp == 0.0 && dq == 0.0 {
        let a = n.map(f64::abs);
        let k = if a[0] >= a[1] && a[0] >= a[2] { 0 } else if a[1] >= a[2] { 1 } else { 2 };
        let (i0, i1) = ((k + 1) % 3, (k + 2) % 3);
        let pr = |x: V3| [x[i0], x[i1]];
        let o = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        let inside = |x: [f64; 2], t2: [[f64; 2]; 3]| {
            let (d0, d1, d2) = (o(t2[0], t2[1], x), o(t2[1], t2[2], x), o(t2[2], t2[0], x));
            (d0 >= 0.0 && d1 >= 0.0 && d2 >= 0.0) || (d0 <= 0.0 && d1 <= 0.0 && d2 <= 0.0)
        };
        let on = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| c[0] >= a[0].min(b[0]) && c[0] <= a[0].max(b[0]) && c[1] >= a[1].min(b[1]) && c[1] <= a[1].max(b[1]);
        let seg = |a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]| {
            let (o1, o2, o3, o4) = (o(a, b, c), o(a, b, d), o(c, d, a), o(c, d, b));
            if ((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0)) && ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0)) {
                return true;
            }
            (o1 == 0.0 && on(a, b, c)) || (o2 == 0.0 && on(a, b, d)) || (o3 == 0.0 && on(c, d, a)) || (o4 == 0.0 && on(c, d, b))
        };
        let (p2, q2, t2) = (pr(p), pr(q), t.map(pr));
        return inside(p2, t2) || inside(q2, t2) || (0..3).any(|i| seg(p2, q2, t2[i], t2[(i + 1) % 3]));
    }
    let x = add(p, scale(sub(q, p), dp / (dp - dq)));
    let s = |a: V3, b: V3| dot(n, cross(sub(b, a), sub(x, a)));
    let (s0, s1, s2) = (s(t[0], t[1]), s(t[1], t[2]), s(t[2], t[0]));
    s0 >= 0.0 && s1 >= 0.0 && s2 >= 0.0
}

/// FYM-GM4d: the crossings [`strip_intersects`] does not look at, for the new faces `all[n_kept..]` against every face
/// of `all` that shares one vertex or one edge with them. One shared vertex s: the faces (s, a, b) and (s, c, d) overlap
/// beyond s exactly when segment a-b meets the second face or c-d meets the first (`touching_cross`). One shared edge:
/// two faces on one line can only overlap when they lie in the same half-plane, i.e. folded flat onto each other
/// (`fold`: unit normals anti-parallel within 1e-9).
fn adjacent_crossing(pos: &[V3], all: &[[u32; 3]], n_kept: usize) -> Option<&'static str> {
    let tri = |t: &[u32; 3]| [pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]];
    let mut by_vertex: HashMap<u32, Vec<u32>> = all[n_kept..].iter().flatten().map(|&v| (v, Vec::new())).collect();
    for (f, t) in all.iter().enumerate() {
        for v in t {
            if let Some(l) = by_vertex.get_mut(v) {
                l.push(f as u32);
            }
        }
    }
    for (fi, t) in all.iter().enumerate().skip(n_kept) {
        let mut nb: Vec<u32> = t.iter().flat_map(|v| by_vertex[v].iter().copied()).filter(|&g| g as usize != fi).collect();
        nb.sort_unstable();
        nb.dedup();
        for g in nb {
            let u = all[g as usize];
            let shared: Vec<u32> = t.iter().copied().filter(|x| u.contains(x)).collect();
            match shared.len() {
                1 => {
                    let s = shared[0];
                    let rest = |x: &[u32; 3]| -> [u32; 2] {
                        let r: Vec<u32> = x.iter().copied().filter(|&v| v != s).collect();
                        [r[0], r[1]]
                    };
                    let (ra, rb) = (rest(t), rest(&u));
                    if seg_meets_tri(pos[ra[0] as usize], pos[ra[1] as usize], tri(&u))
                        || seg_meets_tri(pos[rb[0] as usize], pos[rb[1] as usize], tri(t))
                    {
                        return Some("touching_cross");
                    }
                }
                2 => {
                    let (n1, n2) = (normalize(tri_normal_raw(tri(t)[0], tri(t)[1], tri(t)[2])), normalize(tri_normal_raw(tri(&u)[0], tri(&u)[1], tri(&u)[2])));
                    if dot(n1, n2) < -1.0 + 1e-9 {
                        return Some("fold");
                    }
                }
                _ => {}
            }
        }
    }
    None
}

/// FYM-GM4f: a face whose corners are distinct indices can still have no area (three collinear corners; a sliver
/// whose normal is rounding noise): [`crate::diagnose::tritri::tri_tri`] never reports such a face as crossing, so
/// it would pass every crossing test. Kept only when |normal| > 1e-12 x (longest edge)^2 and everything is finite.
fn face_area_ok(pos: &[V3], t: [u32; 3]) -> bool {
    let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
    let n = norm(tri_normal_raw(a, b, c));
    let l = dist(a, b).max(dist(b, c)).max(dist(c, a));
    n.is_finite() && l.is_finite() && n > 1e-12 * l * l
}

/// FYM-GM4f: the link of every vertex of a `new` face in `all` (the faces around it, each giving the directed link
/// edge from its next to its previous corner) is ONE cycle: the vertex is a disk of the surface, not a pinch where
/// two sheets touch (a closed, oriented edge check alone lets a vertex carry two fans).
fn links_are_disks(all: &[[u32; 3]], new: &[[u32; 3]]) -> bool {
    let mut link: HashMap<u32, HashMap<u32, u32>> = new.iter().flatten().map(|&v| (v, HashMap::new())).collect();
    for t in all {
        for i in 0..3 {
            if let Some(l) = link.get_mut(&t[i]) {
                if l.insert(t[(i + 1) % 3], t[(i + 2) % 3]).is_some() {
                    return false;
                }
            }
        }
    }
    let mut vs: Vec<u32> = link.keys().copied().collect();
    vs.sort_unstable();
    for v in vs {
        let l = &link[&v];
        let Some(&start) = l.keys().min() else { return false };
        let (mut x, mut steps) = (start, 0usize);
        loop {
            let Some(&y) = l.get(&x) else { return false };
            steps += 1;
            x = y;
            if x == start || steps > l.len() {
                break;
            }
        }
        if x != start || steps != l.len() {
            return false;
        }
    }
    true
}

/// FYM-GM4f: `all` is one edge-connected piece (one solid; vertex-touching pieces are two).
fn edge_connected(all: &[[u32; 3]]) -> bool {
    if all.is_empty() {
        return false;
    }
    let mut first: HashMap<u64, u32> = HashMap::with_capacity(all.len() * 2);
    let mut d = crate::edges::Dsu::new(all.len());
    for (f, t) in all.iter().enumerate() {
        for i in 0..3 {
            let k = ekey(t[i], t[(i + 1) % 3]);
            match first.get(&k) {
                Some(&g) => d.union(g, f as u32),
                None => {
                    first.insert(k, f as u32);
                }
            }
        }
    }
    let r0 = d.find(0);
    (1..all.len() as u32).all(|f| d.find(f) == r0)
}

/// FYM-GM4f: the signed volume of the closed surface `all`, summed about the mean corner (not the origin: a solid far
/// from the origin loses its volume to cancellation) and about its bbox's low corner. A closed surface's volume does
/// not depend on that point, so the two must agree within 1e-9 x the sum of the terms' magnitudes, and it must be
/// positive above 1e-12 x that sum; else the volume is not trusted (refused).
fn volume_stable_positive(pos: &[V3], all: &[[u32; 3]]) -> bool {
    let (mut c, mut lo, mut n) = ([0.0; 3], [f64::INFINITY; 3], 0.0);
    for t in all {
        for &v in t {
            let p = pos[v as usize];
            for k in 0..3 {
                c[k] += p[k];
                lo[k] = lo[k].min(p[k]);
            }
            n += 1.0;
        }
    }
    if n == 0.0 {
        return false;
    }
    let c = scale(c, 1.0 / n);
    let vol = |r: V3| -> (f64, f64) {
        let (mut s, mut s_abs) = (0.0, 0.0);
        for t in all {
            let (a, b, d) = (sub(pos[t[0] as usize], r), sub(pos[t[1] as usize], r), sub(pos[t[2] as usize], r));
            let x = dot(a, cross(b, d)) / 6.0;
            s += x;
            s_abs += x.abs();
        }
        (s, s_abs)
    };
    let ((v1, a1), (v2, a2)) = (vol(c), vol(lo));
    v1.is_finite() && v2.is_finite() && a1.is_finite() && a2.is_finite() && v1 > 1e-12 * a1 && v2 > 0.0 && (v1 - v2).abs() <= 1e-9 * a1.max(a2)
}

/// FYM-GM4g: are triangles `v` and `u` PROVABLY disjoint? Separating-axis test (Eberly, "Intersection of
/// Convex Objects: The Method of Separating Axes"; for two triangles the candidate axes are the two normals, the nine
/// edge-edge cross products and, for the coplanar case, the in-plane edge normals n x e of both triangles) on the
/// corners taken relative to `v[0]`. An axis separates only when the projected gap exceeds a forward rounding bound
/// of its own computation (16 x f64::EPSILON x |axis|_1 x the largest relative coordinate, which covers the
/// subtraction and the three-term dot product of both projections and the gap; the axis itself may be any computed
/// vector: a gap on ANY axis proves the true triangles apart). So `true` is a proof for the f64 inputs; `false` means
/// they meet, touch, or the rounding cannot tell (fail closed). Zero-area triangles (collinear or coincident corners)
/// and non-finite input are judged too (a degenerate face that pierces is not apart), not skipped as in
/// [`crate::diagnose::tritri::tri_tri`]. Not a tolerance: it never calls two faces 5e-13 apart "touching" by itself.
fn tris_certainly_apart(v: [V3; 3], u: [V3; 3]) -> bool {
    let o = v[0];
    let a = v.map(|p| sub(p, o));
    let b = u.map(|p| sub(p, o));
    let mut l = 0.0f64;
    for p in a.iter().chain(b.iter()) {
        for &x in p {
            l = l.max(x.abs());
        }
    }
    if !l.is_finite() || a.iter().chain(b.iter()).flatten().any(|x| x.is_nan()) {
        return false;
    }
    let ea = [sub(a[1], a[0]), sub(a[2], a[1]), sub(a[0], a[2])];
    let eb = [sub(b[1], b[0]), sub(b[2], b[1]), sub(b[0], b[2])];
    let (na, nb) = (cross(ea[0], sub(a[2], a[0])), cross(eb[0], sub(b[2], b[0])));
    let mut axes: Vec<V3> = Vec::with_capacity(23);
    axes.push(na);
    axes.push(nb);
    for x in &ea {
        for y in &eb {
            axes.push(cross(*x, *y));
        }
    }
    for e in ea.iter().chain(eb.iter()) {
        axes.push(cross(na, *e));
        axes.push(cross(nb, *e));
    }
    let tol = 16.0 * f64::EPSILON * l;
    axes.iter().any(|&ax| {
        let w = ax[0].abs() + ax[1].abs() + ax[2].abs();
        if !(w > 0.0 && w.is_finite()) {
            return false;
        }
        // any vector is a valid axis: scale to |ax|_1 about 1 (no underflow of the products), bound on the scaled one
        let ax = scale(ax, 1.0 / w);
        let w2 = ax[0].abs() + ax[1].abs() + ax[2].abs();
        let (pa, pb) = (a.map(|p| dot(ax, p)), b.map(|p| dot(ax, p)));
        let (alo, ahi) = (pa[0].min(pa[1]).min(pa[2]), pa[0].max(pa[1]).max(pa[2]));
        let (blo, bhi) = (pb[0].min(pb[1]).min(pb[2]), pb[0].max(pb[1]).max(pb[2]));
        let gap = (blo - ahi).max(alo - bhi);
        w2.is_finite() && gap.is_finite() && gap > tol * w2 + 1e-300
    })
}

/// FYM-GM4g: may the two faces meet? The legacy Moller test (its plane-distance snapping can MOVE a real crossing
/// off the face: GPT-GM4fr P1, a tetrahedron tip 5e-13 above a lid) OR not [`tris_certainly_apart`]: refused unless
/// the separation is proved, never fewer refusals than Moller alone.
fn may_meet(v: [V3; 3], u: [V3; 3]) -> bool {
    crate::diagnose::tritri::tri_tri(v, u) || !tris_certainly_apart(v, u)
}

/// The faces of `faces` that may meet a face of `new` (bbox prefilter, exact and inclusive, then a BVH of them):
/// with `shared_counts`, a face sharing a vertex index counts as meeting (fail closed); without, it is skipped (its
/// contact is judged by [`adjacent_crossing`]), as is the face itself.
fn any_contact(pos: &[V3], new: &[[u32; 3]], faces: &[[u32; 3]], shared_counts: bool) -> bool {
    if new.is_empty() || faces.is_empty() {
        return false;
    }
    let tri = |t: &[u32; 3]| [pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]];
    let bb = |t: &[u32; 3]| -> (V3, V3) {
        let v = tri(t);
        let (mut lo, mut hi) = (v[0], v[0]);
        for p in &v[1..] {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        (lo, hi)
    };
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for t in new {
        let (a, b) = bb(t);
        for k in 0..3 {
            lo[k] = lo[k].min(a[k]);
            hi[k] = hi[k].max(b[k]);
        }
    }
    let near: Vec<[u32; 3]> = faces
        .iter()
        .filter(|t| {
            let (a, b) = bb(t);
            (0..3).all(|k| a[k] <= hi[k] && b[k] >= lo[k])
        })
        .copied()
        .collect();
    if near.is_empty() {
        return false;
    }
    let mut vmap: HashMap<u32, u32> = HashMap::new();
    let mut lp: Vec<V3> = Vec::new();
    let lt: Vec<[u32; 3]> = near
        .iter()
        .map(|t| {
            t.map(|v| {
                *vmap.entry(v).or_insert_with(|| {
                    lp.push(pos[v as usize]);
                    (lp.len() - 1) as u32
                })
            })
        })
        .collect();
    let bvh = Bvh::from_parts(lp, lt);
    let mut cand = Vec::new();
    for t in new {
        let (a, b) = bb(t);
        bvh.query_box(a, b, &mut cand);
        for &g in &cand {
            let u = near[g as usize];
            if u.iter().any(|x| t.contains(x)) {
                if shared_counts {
                    return true;
                }
                continue;
            }
            if may_meet(tri(t), tri(&u)) {
                return true;
            }
        }
    }
    false
}

/// FYM-GM4f: does a `new` face cross (or touch) a retained face outside its component (`others`: the other solids and
/// the faces earlier units added to them)? Components are vertex-disjoint, so a shared vertex is unexpected: counted
/// as a crossing (fail closed). Only the `others` within the bbox of the new faces are looked at. FYM-GM4g: the pair
/// test is [`may_meet`] (an unprovable separation counts as a crossing; degenerate retained faces are judged).
fn crosses_retained(pos: &[V3], new: &[[u32; 3]], others: &[[u32; 3]]) -> bool {
    any_contact(pos, new, others, true)
}

/// FYM-GM4g: the same-component counterpart: a `new` face against every face of kept + new that shares no vertex with
/// it, judged by [`may_meet`]. [`closure_check`]'s strip test (Moller alone) already refused the plain crossings;
/// this refuses what it lets through: snapped-away crossings, zero-area kept faces that pierce, unprovable gaps.
fn self_contact_unsure(pos: &[V3], kept: &[[u32; 3]], new: &[[u32; 3]]) -> bool {
    let mut all = kept.to_vec();
    all.extend(new.iter().copied());
    any_contact(pos, new, &all, false)
}

/// FYM-GM4f guard of every per_region closure choice when `min_weight_fill` is on (bridge, fan and fill alike), in
/// this order (the first failure is the reason): [`closure_check`] (`degenerate`, `not_closed`, `self_intersects`:
/// the FYM-GM4 checks, unchanged), `zero_area` ([`face_area_ok`]), `pinch` ([`links_are_disks`]), `pieces_apart`
/// (the closed component is not one edge-connected piece: separate disks over separate pieces, a hole within a hole),
/// `touching_cross` / `fold` ([`adjacent_crossing`]: also the fan's own faces against each other), `volume_not_positive`
/// ([`volume_stable_positive`]), `crosses_retained` ([`crosses_retained`]: any other retained face of the mesh),
/// `contact_unsure` ([`self_contact_unsure`], FYM-GM4g). Non-adjacent pairs are refused unless their separation is
/// proved ([`may_meet`]). FYM-GM4h: the shared-vertex test of [`adjacent_crossing`] is a conservative union
/// ([`seg_meets_tri`]: adaptive orientation signs OR the legacy float test, plus exact integer signs off the 2^-340 grid;
/// exact signs barring overflow, not an exact classification); the shared-edge `fold` test is still floating point (unit normals,
/// 1e-9): a limit.
fn guarded_check(pos: &[V3], kept: &[[u32; 3]], others: &[[u32; 3]], new: &[[u32; 3]]) -> std::result::Result<(), &'static str> {
    closure_check(pos, kept, new)?;
    if new.iter().any(|&t| !face_area_ok(pos, t)) {
        return Err("zero_area");
    }
    let mut all = kept.to_vec();
    all.extend(new.iter().copied());
    if !links_are_disks(&all, new) {
        return Err("pinch");
    }
    if !edge_connected(&all) {
        return Err("pieces_apart");
    }
    if let Some(w) = adjacent_crossing(pos, &all, kept.len()) {
        return Err(w);
    }
    if !volume_stable_positive(pos, &all) {
        return Err("volume_not_positive");
    }
    if crosses_retained(pos, new, others) {
        return Err("crosses_retained");
    }
    if self_contact_unsure(pos, kept, new) {
        return Err("contact_unsure");
    }
    Ok(())
}

/// FYM-GM4f: for each corner of the new face `t`, the corner of its source face `gt` it takes its attributes from.
/// Shared corners take their own; the others take the source's remaining corners in the same cyclic order, both faces
/// turned to start at their first shared corner, so the result is three DISTINCT corners (a source triangle, never a
/// collapsed one) and does not depend on where `t`'s corner list starts. No shared corner: `gt`'s corners in order.
fn carry_corner_map(t: [u32; 3], gt: [u32; 3]) -> [usize; 3] {
    let Some(s) = (0..3).find(|&k| gt.contains(&t[k])) else { return [0, 1, 2] };
    let j = gt.iter().position(|&x| x == t[s]).expect("shared corner");
    let mut map = [usize::MAX; 3];
    let mut free: Vec<usize> = (1..3).map(|d| (j + d) % 3).filter(|&i| !t.contains(&gt[i])).collect();
    free.reverse(); // popped in cyclic order
    for d in 0..3 {
        let k = (s + d) % 3;
        map[k] = match gt.iter().position(|&x| x == t[k]) {
            Some(i) => i,
            None => free.pop().expect("as many free source corners as unshared corners"),
        };
    }
    map
}

/// FYM-GM4f: the carry of the new face `t` taken from source face `gt` whose own carry is `zg` (an original face:
/// identity; a face an earlier unit added: its carry), its rows re-ordered to `t`'s corners by [`carry_corner_map`].
fn compose_carry(t: [u32; 3], gt: [u32; 3], zg: ZipFace) -> ZipFace {
    let m = carry_corner_map(t, gt);
    ZipFace { src: zg.src, bary: [zg.bary[m[0]], zg.bary[m[1]], zg.bary[m[2]]] }
}

fn pair_loops(pos: &[V3], loops: &[Vec<u32>], bound: f64) -> Option<Vec<(usize, usize)>> {
    let nl = loops.len();
    let mut dm = vec![vec![f64::INFINITY; nl]; nl];
    for a in 0..nl {
        for b in a + 1..nl {
            let d = 0.5 * (loop_mean_dist(pos, &loops[a], &loops[b]) + loop_mean_dist(pos, &loops[b], &loops[a]));
            dm[a][b] = d;
            dm[b][a] = d;
        }
    }
    let best: Vec<usize> = (0..nl).map(|a| (0..nl).min_by(|&x, &y| dm[a][x].total_cmp(&dm[a][y]).then(x.cmp(&y))).unwrap_or(a)).collect();
    let mut pairs = Vec::new();
    for a in 0..nl {
        let b = best[a];
        if b == a || best[b] != a || dm[a][b] > bound {
            return None;
        }
        if a < b {
            pairs.push((a, b));
        }
    }
    Some(pairs)
}

/// A face added by [`per_region`]: (face, carry, component, alive).
type Extra = ([u32; 3], ZipFace, usize, bool);

/// FYM-GM4 `per_region`: see [`SelfShellParams::per_region`]. Per component, all its accepted regions are first tried
/// together (the component path's rule); if that closure is refused, each accepted region (with the facing gap faces
/// its own growth reaches first and the small kept pieces its removal cuts off) is removed on its own; its rim loops are
/// closed by the bridge when they pair, else every loop is capped by a fan around its centroid (the last-resort fill
/// form of the T210 seal); the closure is kept only when the component is closed and consistently oriented again and
/// no new face crosses a face of the component, else this region stays and the next one is tried.
#[allow(clippy::too_many_arguments)]
fn per_region(
    mut pos: Vec<V3>,
    tris: &[[u32; 3]],
    lab: &[u32],
    members: &[Vec<u32>],
    comp_diag: &[f64],
    flags: &[u8],
    mut label: Vec<u32>,
    order: &[u32],
    p: &SelfShellParams,
    mut rep: SelfShellReport,
) -> (TriMesh, Vec<ZipFace>, SelfShellReport) {
    let nf = tris.len();
    let tri_area = |pos: &[V3], t: [u32; 3]| 0.5 * norm(tri_normal_raw(pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]));
    // growth over FACING faces; a grown face joins the region whose breadth-first growth reaches it first
    {
        let mut e2f: HashMap<u64, Vec<u32>> = HashMap::new();
        for f in 0..nf {
            if label[f] != u32::MAX || flags[f] & 2 != 0 {
                let t = tris[f];
                for i in 0..3 {
                    e2f.entry(ekey(t[i], t[(i + 1) % 3])).or_default().push(f as u32);
                }
            }
        }
        let mut queue: std::collections::VecDeque<u32> = (0..nf as u32).filter(|&f| label[f as usize] != u32::MAX).collect();
        while let Some(f) = queue.pop_front() {
            let t = tris[f as usize];
            for i in 0..3 {
                if let Some(nb) = e2f.get(&ekey(t[i], t[(i + 1) % 3])) {
                    for &g in nb {
                        if label[g as usize] == u32::MAX && flags[g as usize] & 2 != 0 && lab[g as usize] == lab[f as usize] {
                            label[g as usize] = label[f as usize];
                            rep.grown_faces += 1;
                            queue.push_back(g);
                        }
                    }
                }
            }
        }
    }
    let mut faces_of: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (f, &l) in label.iter().enumerate() {
        if l != u32::MAX {
            faces_of.entry(l).or_default().push(f as u32);
        }
    }
    drop(label);
    // units: per component (ordered by its largest region) first ALL its regions together (the component path's
    // rule, so a gap split into several hidden regions still closes as one), then each region alone; a unit whose
    // faces are already gone is skipped. A failed all-regions unit is not counted as a refusal (its regions follow).
    let mut comp_units: Vec<(usize, Vec<u32>)> = Vec::new();
    for &r in order {
        let Some(rf) = faces_of.get(&r) else { continue };
        let c = lab[rf[0] as usize] as usize;
        match comp_units.iter_mut().find(|(cc, _)| *cc == c) {
            Some((_, v)) => v.push(r),
            None => comp_units.push((c, vec![r])),
        }
    }
    let mut units: Vec<(Vec<u32>, bool)> = Vec::new();
    for (_, rs) in comp_units {
        if rs.len() > 1 {
            units.push((rs.clone(), true));
        }
        for r in rs {
            units.push((vec![r], false));
        }
    }
    let mut alive = vec![true; nf];
    // new faces: (face, carry, component, alive)
    let mut extra: Vec<Extra> = Vec::new();
    let mut changed = vec![false; members.len()];
    for (k, (unit, whole)) in units.iter().enumerate() {
        crate::progress::tick(k, units.len());
        let whole = *whole;
        let refuse = |rep: &mut SelfShellReport, why: &str| {
            if !whole {
                *rep.regions_refused.entry(why.to_string()).or_insert(0) += 1;
            }
        };
        let rem: Vec<usize> =
            unit.iter().filter_map(|r| faces_of.get(r)).flatten().map(|&f| f as usize).filter(|&f| alive[f]).collect();
        if rem.is_empty() {
            continue;
        }
        let c = lab[rem[0]] as usize;
        let tri_of = |id: usize, extra: &[Extra]| if id < nf { tris[id] } else { extra[id - nf].0 };
        let cur: Vec<usize> = members[c]
            .iter()
            .map(|&f| f as usize)
            .filter(|&f| alive[f])
            .chain(extra.iter().enumerate().filter(|(_, e)| e.3 && e.2 == c).map(|(i, _)| nf + i))
            .collect();
        let in_rem: std::collections::HashSet<usize> = rem.iter().copied().collect();
        let removed_area: f64 = rem.iter().map(|&f| tri_area(&pos, tris[f])).sum();
        let mut gone: Vec<usize> = rem.clone();
        let kept0: Vec<usize> = cur.iter().copied().filter(|id| !in_rem.contains(id)).collect();
        // islands (as the component path): kept pieces other than the largest, small next to the removed area
        let mut island = vec![false; kept0.len()];
        {
            let mut e1: HashMap<u64, u32> = HashMap::new();
            let mut kd = crate::edges::Dsu::new(kept0.len());
            for (i, &id) in kept0.iter().enumerate() {
                let t = tri_of(id, &extra);
                for j in 0..3 {
                    let kk = ekey(t[j], t[(j + 1) % 3]);
                    match e1.get(&kk) {
                        Some(&g) => kd.union(g, i as u32),
                        None => {
                            e1.insert(kk, i as u32);
                        }
                    }
                }
            }
            let mut piece_area: BTreeMap<u32, f64> = BTreeMap::new();
            for (i, &id) in kept0.iter().enumerate() {
                *piece_area.entry(kd.find(i as u32)).or_insert(0.0) += tri_area(&pos, tri_of(id, &extra));
            }
            let main = piece_area.iter().max_by(|x, y| x.1.total_cmp(y.1).then(y.0.cmp(x.0))).map(|(&r, _)| r);
            for (i, isl) in island.iter_mut().enumerate() {
                let rr = kd.find(i as u32);
                if Some(rr) != main && piece_area[&rr] < ISLAND_SHARE * removed_area {
                    *isl = true;
                }
            }
        }
        let mut kept: Vec<usize> = Vec::with_capacity(kept0.len());
        for (i, &id) in kept0.iter().enumerate() {
            if island[i] {
                gone.push(id);
            } else {
                kept.push(id);
            }
        }
        let kept_t: Vec<[u32; 3]> = kept.iter().map(|&id| tri_of(id, &extra)).collect();
        let Some(loops) = boundary_loops(&kept_t) else {
            refuse(&mut rep, "rim_not_simple_loops");
            continue;
        };
        if loops.is_empty() || loops.len() > p.max_loops {
            refuse(&mut rep, if loops.is_empty() { "rim_none" } else { "rim_too_many_loops" });
            continue;
        }
        // FYM-GM4f (with min_weight_fill only): every retained face outside this component, the faces earlier units
        // added to other components included, so no closure choice may cross another solid
        let others: Vec<[u32; 3]> = if p.min_weight_fill {
            (0..nf)
                .filter(|&f| alive[f] && lab[f] as usize != c)
                .map(|f| tris[f])
                .chain(extra.iter().filter(|e| e.3 && e.2 != c).map(|e| e.0))
                .collect()
        } else {
            Vec::new()
        };
        let (new, kind) = match decide_closure_in(&mut pos, &kept_t, &others, &loops, p.max_bridge_rel * comp_diag[c], removed_area, p.min_weight_fill) {
            Ok(x) => x,
            Err(why) => {
                if !whole && why.contains("+fill_") && rep.fill_refusals.len() < 32 {
                    let flat = |l: &[u32]| {
                        let (mut va, mut per) = ([0.0; 3], 0.0);
                        for i in 0..l.len() {
                            let (a, b) = (pos[l[i] as usize], pos[l[(i + 1) % l.len()] as usize]);
                            va = add(va, cross(a, b));
                            per += dist(a, b);
                        }
                        if per > 0.0 { 0.5 * norm(va) / (per * per / (4.0 * std::f64::consts::PI)) } else { 0.0 }
                    };
                    rep.fill_refusals.push(FillRefusal {
                        why: why.clone(),
                        loop_vertices: loops.iter().map(|l| l.len()).collect(),
                        loop_flatness: loops.iter().map(|l| flat(l)).collect(),
                    });
                }
                refuse(&mut rep, &why);
                continue;
            }
        };
        let bridged = kind == Closure::Bridge;
        // accepted: carry of a new face = the kept face across its reversed loop edge
        let mut owner: HashMap<(u32, u32), usize> = HashMap::new();
        for &id in &kept {
            let t = tri_of(id, &extra);
            for i in 0..3 {
                owner.insert((t[i], t[(i + 1) % 3]), id);
            }
        }
        // FYM-GM4d: a fill face may carry its rim edge in any position, or none (a face on two diagonals): then the
        // kept face owning the rim edge that leaves its first corner (every corner of a fill face is a rim vertex)
        let mut rim_of: HashMap<u32, usize> = HashMap::new();
        if kind == Closure::Fill {
            for l in &loops {
                for i in 0..l.len() {
                    if let Some(&g) = owner.get(&(l[i], l[(i + 1) % l.len()])) {
                        rim_of.entry(l[i]).or_insert(g);
                    }
                }
            }
        }
        let carries: Vec<ZipFace> = new
            .iter()
            .map(|t| if kind == Closure::Fill {
                let g = (0..3)
                    .find_map(|e| owner.get(&(t[(e + 1) % 3], t[e])).copied())
                    .or_else(|| t.iter().find_map(|v| rim_of.get(v).copied()));
                // every fill corner is a rim vertex, so `g` exists; no stand-in source. FYM-GM4f: the corners are
                // mapped by `compose_carry` (three distinct source corners; an added source's carry re-ordered to
                // this face's corners, not returned as it is)
                let g = g.expect("a fill face has a rim vertex");
                let zg = if g >= nf { extra[g - nf].1 } else { ZipFace { src: g as u32, bary: IDENT } };
                compose_carry(*t, tri_of(g, &extra), zg)
            } else { match owner.get(&(t[1], t[0])) {
                Some(&g) if g < nf => {
                    let gt = tris[g];
                    let corner = |v: u32| -> [f64; 3] {
                        let mut w = [0.0; 3];
                        let i = gt.iter().position(|&x| x == v).unwrap_or_else(|| (0..3).find(|&i| gt[i] != t[0] && gt[i] != t[1]).unwrap_or(0));
                        w[i] = 1.0;
                        w
                    };
                    ZipFace { src: g as u32, bary: [corner(t[0]), corner(t[1]), corner(t[2])] }
                }
                Some(&g) => extra[g - nf].1,
                None => ZipFace { src: members[c][0], bary: IDENT },
            } })
            .collect();
        for &id in &gone {
            if id < nf {
                alive[id] = false;
                rep.faces_removed += 1;
            } else {
                extra[id - nf].3 = false;
            }
        }
        if bridged {
            rep.regions_bridged += 1;
            rep.bridge_faces += new.len();
            rep.loops_bridged += loops.len();
        } else if kind == Closure::Fill {
            rep.regions_filled += 1;
            rep.fill_faces += new.len();
        } else {
            rep.regions_capped += 1;
            rep.cap_faces += new.len();
        }
        rep.island_faces += gone.len() - rem.len();
        changed[c] = true;
        for (t, z) in new.into_iter().zip(carries) {
            extra.push((t, z, c, true));
        }
    }
    crate::progress::tick(units.len(), units.len().max(1));
    rep.components_changed = changed.iter().filter(|&&x| x).count();
    let mut out_t: Vec<[u32; 3]> = Vec::with_capacity(nf);
    let mut out_z: Vec<ZipFace> = Vec::with_capacity(nf);
    for (f, t) in tris.iter().enumerate() {
        if alive[f] {
            out_t.push(*t);
            out_z.push(ZipFace { src: f as u32, bary: IDENT });
        }
    }
    for (t, z, _, a) in extra {
        if a {
            out_t.push(t);
            out_z.push(z);
        }
    }
    let mut out = TriMesh::new(pos, out_t);
    out.remove_unreferenced();
    rep.watertight_out = crate::watertight::topo_summary(&out).watertight;
    (out, out_z, rep)
}

#[cfg(test)]
mod gm4b_tests {
    use super::*;

    /// A thick ring (the rectangle r 0.5..1, z 0..1 revolved in 12 steps; every quad built by the same rule, so the
    /// closed surface is consistently oriented) and the profile edge index of its top annulus.
    pub(super) fn thick_ring() -> (Vec<V3>, Vec<[u32; 3]>, Vec<bool>) {
        let prof = [(1.0, 0.0), (1.0, 1.0), (0.5, 1.0), (0.5, 0.0)];
        let n = 12usize;
        let v = |k: usize, i: usize| ((k % 4) * n + (i % n)) as u32;
        let mut pos = Vec::new();
        for &(r, zz) in &prof {
            for i in 0..n {
                let a = std::f64::consts::TAU * i as f64 / n as f64;
                pos.push([r * a.cos(), r * a.sin(), zz]);
            }
        }
        let (mut tris, mut top) = (Vec::new(), Vec::new());
        for k in 0..4 {
            for i in 0..n {
                tris.push([v(k, i), v(k, i + 1), v(k + 1, i + 1)]);
                tris.push([v(k, i), v(k + 1, i + 1), v(k + 1, i)]);
                top.extend([k == 1, k == 1]);
            }
        }
        (pos, tris, top)
    }

    /// FYM-GM4b (kills FYM-GM4's surviving mutant M3, "no closed + oriented check"): the thick ring without its top
    /// annulus has two rim loops (a double wall open at the rim); bridging them closes the surface, and the same strip
    /// with its winding reversed also puts exactly two faces on every edge, but against its neighbours: refused as
    /// `not_closed`.
    #[test]
    fn gm4b_bridge_that_closes_but_misorients_is_refused() {
        let (pos, all, top) = thick_ring();
        assert!(closed_oriented(&all));
        let kept: Vec<[u32; 3]> = all.iter().zip(&top).filter(|(_, t)| !**t).map(|(f, _)| *f).collect();
        let loops = boundary_loops(&kept).unwrap();
        assert_eq!(loops.len(), 2);
        let strip = bridge(&pos, &loops[0], &loops[1]);
        let rev: Vec<[u32; 3]> = strip.iter().map(|t| [t[0], t[2], t[1]]).collect();
        let r = [closure_check(&pos, &kept, &strip), closure_check(&pos, &kept, &rev)];
        // one winding closes the ring, the other is refused for its orientation
        assert!(r.contains(&Ok(())) && r.contains(&Err("not_closed")), "{r:?}");
        let flipped = if r[0] == Ok(()) { rev } else { strip };
        // every edge has two faces with the flipped strip: only the orientation is wrong
        let mut cnt: HashMap<u64, u32> = HashMap::new();
        for t in kept.iter().chain(&flipped) {
            for i in 0..3 {
                *cnt.entry(ekey(t[i], t[(i + 1) % 3])).or_insert(0) += 1;
            }
        }
        assert!(cnt.values().all(|&n| n == 2), "the mis-oriented strip still closes every edge");
    }

    #[test]
    fn gm4b_closure_must_be_smaller_than_what_it_removes() {
        assert!(closure_area_ok(0.004, 0.0142));
        assert!(closure_area_ok(0.0071, 0.0142));
        assert!(!closure_area_ok(0.0135, 0.0142), "the reference's cap: about as large as the removed layer");
        assert!(!closure_area_ok(1e-9, 0.0));
    }
}

#[cfg(test)]
mod gm4d_tests {
    use super::*;

    /// The unit cube, outward, two faces per side; also the indices of its two top (z = 1) and two front (y = 0) faces.
    pub(super) fn cube() -> (Vec<V3>, Vec<[u32; 3]>, Vec<usize>, Vec<usize>) {
        let pos: Vec<V3> = (0..8).map(|i| [(i & 1) as f64, ((i >> 1) & 1) as f64, ((i >> 2) & 1) as f64]).collect();
        // quads counter-clockwise seen from outside
        let quads = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
        let mut tris = Vec::new();
        for q in quads {
            tris.push([q[0], q[1], q[2]]);
            tris.push([q[0], q[2], q[3]]);
        }
        (pos, tris, vec![2, 3], vec![4, 5])
    }

    /// A prism over the concave U polygon (0,0) (3,0) (3,3) (2,3) (2,1) (1,1) (1,3) (0,3), z 0..1, outward; and the
    /// number of its top faces (the last six).
    pub(super) fn u_prism() -> (Vec<V3>, Vec<[u32; 3]>, usize) {
        let poly = [(0.0, 0.0), (3.0, 0.0), (3.0, 3.0), (2.0, 3.0), (2.0, 1.0), (1.0, 1.0), (1.0, 3.0), (0.0, 3.0)];
        let n = poly.len() as u32;
        let mut pos: Vec<V3> = poly.iter().map(|&(x, y)| [x, y, 0.0]).collect();
        pos.extend(poly.iter().map(|&(x, y)| [x, y, 1.0]));
        let tri2d = [[0, 1, 4], [0, 4, 5], [1, 2, 4], [2, 3, 4], [0, 5, 6], [0, 6, 7]];
        let mut tris: Vec<[u32; 3]> = tri2d.iter().map(|t| [t[0], t[2], t[1]]).collect(); // bottom, facing -z
        for i in 0..n {
            let j = (i + 1) % n;
            tris.push([i, j, n + j]);
            tris.push([i, n + j, n + i]);
        }
        tris.extend(tri2d.iter().map(|t| [n + t[0], n + t[1], n + t[2]])); // top, facing +z
        (pos, tris, 6)
    }

    fn area(pos: &[V3], f: &[[u32; 3]]) -> f64 {
        f.iter().map(|&t| tri_area_of(pos, t)).sum()
    }

    /// FYM-GM4d, kills FYM-GM4b's surviving mutant M5 ("no closure-area guard"): the cube without its top has one
    /// planar convex rim loop; its centroid fan passes every check of `closure_check` (accepted when the removed area is
    /// large), but it is exactly as large as the removed top, so only the area guard refuses it. The same for a min-weight
    /// fill of the U prism's concave top.
    #[test]
    fn gm4d_m5_a_valid_closure_as_large_as_the_removed_area_is_refused_by_the_area_guard_alone() {
        let (pos0, all, top, _) = cube();
        let kept: Vec<[u32; 3]> = all.iter().enumerate().filter(|(f, _)| !top.contains(f)).map(|(_, t)| *t).collect();
        let loops = boundary_loops(&kept).unwrap();
        assert_eq!(loops.len(), 1);
        let removed = area(&pos0, &[all[2], all[3]]);
        assert!((removed - 1.0).abs() < 1e-12);
        let mut pos = pos0.clone();
        let (fan, kind) = decide_closure(&mut pos, &kept, &loops, 0.1, 100.0, false).expect("a valid fan");
        assert_eq!(kind, Closure::Cap);
        assert_eq!(closure_check(&pos, &kept, &fan), Ok(()));
        assert!((area(&pos, &fan) - removed).abs() < 1e-12);
        let mut pos = pos0.clone();
        assert_eq!(decide_closure(&mut pos, &kept, &loops, 0.1, removed, false), Err("cap_not_smaller".to_string()));
        assert_eq!(pos.len(), pos0.len(), "a refusal leaves the positions as they were");
        // the fill path has the same guard
        let (upos, uall, ntop) = u_prism();
        let ukept = uall[..uall.len() - ntop].to_vec();
        let uloops = boundary_loops(&ukept).unwrap();
        let utop_area = area(&upos, &uall[uall.len() - ntop..]);
        let mut p2 = upos.clone();
        assert!(matches!(decide_closure(&mut p2, &ukept, &uloops, 0.1, 100.0, true), Ok((_, Closure::Fill))));
        let mut p3 = upos.clone();
        assert_eq!(decide_closure(&mut p3, &ukept, &uloops, 0.1, utop_area, true), Err("fill_not_smaller".to_string()));
    }

    /// FYM-GM4d, the refusal sequence by loop class (bridge, then centroid fan, then the opt-in min-weight fill):
    /// - convex planar loop (cube top): the fan closes it, the fill is never tried;
    /// - convex NON-planar loop (cube without top and front: bent over an edge): the fan closes it;
    /// - concave planar loop (U prism top): the fan's centroid lies in the notch, outside the polygon, and its faces
    ///   run across the notch walls: refused `cap_self_intersects`; the min-weight fill stays inside the polygon (its area
    ///   is the polygon's, 7) and is kept;
    /// - two nested coplanar loops (thick ring without its top annulus) that do not pair: both disks overlap, for the
    ///   fan and for the fill: refused, the fill never covers a hole within a hole.
    #[test]
    fn gm4d_refusal_sequence_by_loop_class() {
        let (pos0, all, top, front) = cube();
        let kept: Vec<[u32; 3]> = all.iter().enumerate().filter(|(f, _)| !top.contains(f)).map(|(_, t)| *t).collect();
        let loops = boundary_loops(&kept).unwrap();
        let mut pos = pos0.clone();
        assert!(matches!(decide_closure(&mut pos, &kept, &loops, 0.1, 100.0, true), Ok((_, Closure::Cap))));
        let bent: Vec<[u32; 3]> = all.iter().enumerate().filter(|(f, _)| !top.contains(f) && !front.contains(f)).map(|(_, t)| *t).collect();
        let bl = boundary_loops(&bent).unwrap();
        assert_eq!((bl.len(), bl[0].len()), (1, 6));
        let mut pos = pos0.clone();
        assert!(matches!(decide_closure(&mut pos, &bent, &bl, 0.1, 100.0, true), Ok((_, Closure::Cap))));
        // concave planar
        let (upos, uall, ntop) = u_prism();
        let ukept = uall[..uall.len() - ntop].to_vec();
        let ul = boundary_loops(&ukept).unwrap();
        assert_eq!((ul.len(), ul[0].len()), (1, 8));
        let mut p = upos.clone();
        assert_eq!(decide_closure(&mut p, &ukept, &ul, 0.1, 100.0, false), Err("bridge_single_loop+cap_self_intersects".to_string()));
        let mut p = upos.clone();
        let (fill, kind) = decide_closure(&mut p, &ukept, &ul, 0.1, 100.0, true).unwrap();
        assert_eq!((kind, fill.len(), p.len()), (Closure::Fill, 6, upos.len()), "no new vertex");
        assert!((area(&upos, &fill) - 7.0).abs() < 1e-12, "the fill covers the polygon once");
        for t in &fill {
            assert!(tri_normal_raw(upos[t[0] as usize], upos[t[1] as usize], upos[t[2] as usize])[2] > 0.0);
        }
        // nested coplanar loops
        let (rpos, rall, rtop) = super::gm4b_tests::thick_ring();
        let rkept: Vec<[u32; 3]> = rall.iter().zip(&rtop).filter(|(_, t)| !**t).map(|(f, _)| *f).collect();
        let rl = boundary_loops(&rkept).unwrap();
        assert_eq!(rl.len(), 2);
        let mut p = rpos.clone();
        assert_eq!(
            decide_closure(&mut p, &rkept, &rl, 1e-9, 100.0, true),
            Err("bridge_unpaired+cap_self_intersects+fill_self_intersects".to_string())
        );
        assert_eq!(p.len(), rpos.len());
    }

    /// FYM-GM4d: loops on two kept pieces (an island cut off inside a ring) are refused before any fill is built.
    #[test]
    fn gm4d_loops_on_two_pieces_are_never_filled_one_by_one() {
        let (pos0, all, top, _) = cube();
        let kept: Vec<[u32; 3]> = all.iter().enumerate().filter(|(f, _)| !top.contains(f)).map(|(_, t)| *t).collect();
        let mut pos = pos0.clone();
        let off = pos.len() as u32;
        pos.extend(pos0.iter().map(|p| [p[0] + 3.0, p[1], p[2]]));
        let mut two = kept.clone();
        two.extend(kept.iter().map(|t| t.map(|v| v + off)));
        let loops = boundary_loops(&two).unwrap();
        assert_eq!(fill_loops(&pos, &two, &loops), Err("pieces_apart"));
        assert!(fill_loops(&pos0, &kept, &boundary_loops(&kept).unwrap()).is_ok());
    }

    /// FYM-GM4d: a rim loop longer than [`FILL_DP_MAX`] is split by chords and filled piece by piece (a 400-gon and a
    /// star-shaped concave 1200-gon prism without its top: n - 2 faces, the polygon's area); longer than
    /// [`FILL_LOOP_MAX`]: refused.
    #[test]
    fn gm4d_long_loops_are_split_by_chords() {
        let area_of = area;
        let prism = |poly: &[(f64, f64)]| -> (Vec<V3>, Vec<[u32; 3]>, f64) {
            let n = poly.len() as u32;
            let mut pos: Vec<V3> = poly.iter().map(|&(x, y)| [x, y, 0.0]).collect();
            pos.extend(poly.iter().map(|&(x, y)| [x, y, 1.0]));
            pos.push([0.0, 0.0, 0.0]); // bottom centre (the polygons are star-shaped from the origin)
            let c = 2 * n;
            let mut tris: Vec<[u32; 3]> = (0..n).map(|i| [c, (i + 1) % n, i]).collect();
            for i in 0..n {
                let j = (i + 1) % n;
                tris.push([i, j, n + j]);
                tris.push([i, n + j, n + i]);
            }
            let area: f64 = (0..poly.len()).map(|i| {
                let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
                0.5 * (a.0 * b.1 - a.1 * b.0)
            }).sum();
            (pos, tris, area)
        };
        for (n, wobble) in [(400usize, 0.0), (1200, 0.3)] {
            let poly: Vec<(f64, f64)> = (0..n)
                .map(|i| {
                    let a = std::f64::consts::TAU * i as f64 / n as f64;
                    let r = 1.0 + wobble * (7.0 * a).sin();
                    (r * a.cos(), r * a.sin())
                })
                .collect();
            let (pos, kept, area) = prism(&poly);
            let loops = boundary_loops(&kept).unwrap();
            assert_eq!((loops.len(), loops[0].len()), (1, n));
            let f = fill_loops(&pos, &kept, &loops).unwrap_or_else(|e| panic!("{n}-gon: {e}"));
            assert_eq!(f.len(), n - 2);
            assert!((area_of(&pos, &f) - area).abs() < 1e-9 * area, "{n}-gon covered once");
        }
        let big: Vec<(f64, f64)> = (0..FILL_LOOP_MAX + 1).map(|i| {
            let a = std::f64::consts::TAU * i as f64 / (FILL_LOOP_MAX + 1) as f64;
            (a.cos(), a.sin())
        }).collect();
        let (pos, kept, _) = prism(&big);
        assert_eq!(fill_loops(&pos, &kept, &boundary_loops(&kept).unwrap()), Err("loop_too_long"));
    }

    /// FYM-GM4d: an inside-out component (negative volume) is never filled, although its closure is closed, oriented
    /// and crosses nothing.
    #[test]
    fn gm4d_fill_of_an_inside_out_component_is_refused() {
        let (pos, all, top, _) = cube();
        let kept: Vec<[u32; 3]> = all.iter().enumerate().filter(|(f, _)| !top.contains(f)).map(|(_, t)| *t).collect();
        assert!(fill_loops(&pos, &kept, &boundary_loops(&kept).unwrap()).is_ok());
        let inv: Vec<[u32; 3]> = kept.iter().map(|t| [t[0], t[2], t[1]]).collect();
        assert_eq!(fill_loops(&pos, &inv, &boundary_loops(&inv).unwrap()), Err("volume_not_positive"));
    }

    /// FYM-GM4d `adjacent_crossing`: what `strip_intersects` skips (faces that share a vertex or an edge).
    #[test]
    fn gm4d_adjacent_crossings_are_found() {
        // new face 3 shares vertex 0 with kept face 0 and pierces it
        let pos: Vec<V3> = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.5, 0.5, -1.0], [0.5, 0.5, 1.0], [-1.0, -1.0, 0.0], [-1.0, 0.0, 0.0]];
        assert_eq!(adjacent_crossing(&pos, &[[0, 1, 2], [0, 3, 4]], 1), Some("touching_cross"));
        // the same vertex, apart: none
        assert_eq!(adjacent_crossing(&pos, &[[0, 1, 2], [0, 5, 6]], 1), None);
        // folded flat onto its neighbour across the shared edge 0-1
        let f: Vec<V3> = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.3, 1.0, 0.0], [0.6, 0.5, 0.0], [0.5, -1.0, 0.0]];
        assert_eq!(adjacent_crossing(&f, &[[0, 1, 2], [1, 0, 3]], 1), Some("fold"));
        assert_eq!(adjacent_crossing(&f, &[[0, 1, 2], [1, 0, 4]], 1), None);
    }
}

/// FYM-GM4f: every per_region closure choice is guarded (with `min_weight_fill`) against all retained faces; the
/// review GPT-GM4v's cases. Each test states what the default (key off) still does: unchanged on purpose.
#[cfg(test)]
mod gm4f_tests {
    use super::gm4d_tests::{cube, u_prism};
    use super::*;

    /// GPT-GM4v's M12 case: A B C D E = 0..4 at (0,0,0) (6,0,0) (0,6,0) (0,0,-1) `e`; the kept disk BAE, ADE, DBE,
    /// CBD, ACD has ONE rim loop A C B, whose only triangulation ABC shares a vertex with every kept face.
    fn m12(e: V3) -> (Vec<V3>, Vec<[u32; 3]>) {
        (vec![[0.0, 0.0, 0.0], [6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, -1.0], e], vec![[1, 0, 4], [0, 3, 4], [3, 1, 4], [2, 1, 3], [0, 2, 3]])
    }

    /// Outward faces of the tetrahedron on four new vertices appended to `pos` (corner `a`, `b`, `c` then apex `d`).
    pub(super) fn tetra(pos: &mut Vec<V3>, v: [V3; 4]) -> Vec<[u32; 3]> {
        let o = pos.len() as u32;
        pos.extend(v);
        let c = scale(add(add(v[0], v[1]), add(v[2], v[3])), 0.25);
        [[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]]
            .iter()
            .map(|t| {
                let n = tri_normal_raw(v[t[0]], v[t[1]], v[t[2]]);
                let fc = scale(add(add(v[t[0]], v[t[1]]), v[t[2]]), 1.0 / 3.0);
                let t = t.map(|i| o + i as u32);
                if dot(n, sub(fc, c)) > 0.0 { t } else { [t[0], t[2], t[1]] }
            })
            .collect()
    }

    /// M12 (FYM-GM4d's surviving mutant "adjacent-crossing guard off", now killed at the caller): DE pierces ABC
    /// at (1,2,0); the strip test skips ABC entirely (it shares a vertex with every kept face), so only the
    /// touching-cross guard refuses it. The fan's DBE x CAG is a plain crossing. Target: `--lib gm4f_m12`.
    #[test]
    fn gm4f_m12_fill_crossing_a_face_it_shares_one_vertex_with_is_refused_by_decide_closure() {
        let (pos0, kept) = m12([2.0, 4.0, 1.0]);
        let loops = boundary_loops(&kept).unwrap();
        assert_eq!((loops.len(), loops[0].len()), (1, 3));
        assert_eq!(closure_check(&pos0, &kept, &[[0, 1, 2]]), Ok(()), "the strip test alone accepts ABC");
        assert_eq!(fill_loops(&pos0, &kept, &loops), Err("touching_cross"));
        let mut pos = pos0.clone();
        assert_eq!(
            decide_closure(&mut pos, &kept, &loops, 0.0, 40.0, true),
            Err("bridge_single_loop+cap_self_intersects+fill_touching_cross".to_string())
        );
        assert_eq!(pos, pos0, "atomic: the fan's centroid is gone again");
        let mut pos = pos0.clone();
        assert_eq!(decide_closure(&mut pos, &kept, &loops, 0.0, 40.0, false), Err("bridge_single_loop+cap_self_intersects".to_string()));
        assert_eq!(pos, pos0);
    }

    /// GPT-GM4v's product counterexample (E at (4,2,1)): DE pierces z = 0 at P = (2,1,0) inside the fan face ABG,
    /// which shares A with ADE; no fan face crosses a kept face it shares no vertex with, so the default fan (key off)
    /// is ACCEPTED (the bypass, unchanged by default); guarded, the fan and the fill are refused `touching_cross`.
    #[test]
    fn gm4f_fan_crossing_a_face_it_shares_one_vertex_with_is_refused_when_guarded() {
        let (pos0, kept) = m12([4.0, 2.0, 1.0]);
        let loops = boundary_loops(&kept).unwrap();
        let mut pos = pos0.clone();
        let (fan, kind) = decide_closure(&mut pos, &kept, &loops, 0.0, 40.0, false).expect("default: the crossing fan passes");
        assert_eq!((kind, fan.len(), pos.len()), (Closure::Cap, 3, pos0.len() + 1));
        assert_eq!(closure_check(&pos, &kept, &fan), Ok(()));
        let mut all = kept.clone();
        all.extend(fan.iter().copied());
        assert_eq!(adjacent_crossing(&pos, &all, kept.len()), Some("touching_cross"), "yet the fan crosses ADE");
        let mut pos = pos0.clone();
        assert_eq!(
            decide_closure(&mut pos, &kept, &loops, 0.0, 40.0, true),
            Err("bridge_single_loop+cap_touching_cross+fill_touching_cross".to_string())
        );
        assert_eq!(pos, pos0);
    }

    /// Separate disks over separate pieces: two open cubes 3 apart, loops unpaired. Default: both fanned, accepted;
    /// guarded: `pieces_apart` for the fan as for the fill.
    #[test]
    fn gm4f_fans_over_two_pieces_are_refused_when_guarded() {
        let (pos0, all, top, _) = cube();
        let kept: Vec<[u32; 3]> = all.iter().enumerate().filter(|(f, _)| !top.contains(f)).map(|(_, t)| *t).collect();
        let mut pos = pos0.clone();
        let off = pos.len() as u32;
        pos.extend(pos0.iter().map(|p| [p[0] + 3.0, p[1], p[2]]));
        let mut two = kept.clone();
        two.extend(kept.iter().map(|t| t.map(|v| v + off)));
        let loops = boundary_loops(&two).unwrap();
        assert_eq!(loops.len(), 2);
        let base = pos.clone();
        assert!(matches!(decide_closure(&mut pos, &two, &loops, 0.1, 100.0, false), Ok((_, Closure::Cap))));
        let mut pos = base.clone();
        assert_eq!(decide_closure(&mut pos, &two, &loops, 0.1, 100.0, true), Err("bridge_unpaired+cap_pieces_apart+fill_pieces_apart".to_string()));
        assert_eq!(pos, base);
    }

    /// Inside-out solids: the default fan and bridge close them (closed, oriented, no crossing); guarded, the
    /// volume must be positive for every choice.
    #[test]
    fn gm4f_inside_out_fan_and_bridge_are_refused_when_guarded() {
        let (pos0, all, top, _) = cube();
        let kept: Vec<[u32; 3]> = all.iter().enumerate().filter(|(f, _)| !top.contains(f)).map(|(_, t)| *t).collect();
        let inv: Vec<[u32; 3]> = kept.iter().map(|t| [t[0], t[2], t[1]]).collect();
        let il = boundary_loops(&inv).unwrap();
        let mut pos = pos0.clone();
        assert!(matches!(decide_closure(&mut pos, &inv, &il, 0.1, 100.0, false), Ok((_, Closure::Cap))));
        let mut pos = pos0.clone();
        assert_eq!(
            decide_closure(&mut pos, &inv, &il, 0.1, 100.0, true),
            Err("bridge_single_loop+cap_volume_not_positive+fill_volume_not_positive".to_string())
        );
        assert_eq!(pos, pos0);
        // the thick ring without its top annulus: the bridge closes it; inside out, only the default keeps it
        let (rpos, rall, rtop) = super::gm4b_tests::thick_ring();
        let rkept: Vec<[u32; 3]> = rall.iter().zip(&rtop).filter(|(_, t)| !**t).map(|(f, _)| *f).collect();
        let rl = boundary_loops(&rkept).unwrap();
        let mut p = rpos.clone();
        assert!(matches!(decide_closure(&mut p, &rkept, &rl, 10.0, 100.0, true), Ok((_, Closure::Bridge))), "guarded, outward: bridged");
        let rinv: Vec<[u32; 3]> = rkept.iter().map(|t| [t[0], t[2], t[1]]).collect();
        let ril = boundary_loops(&rinv).unwrap();
        let mut p = rpos.clone();
        assert!(matches!(decide_closure(&mut p, &rinv, &ril, 10.0, 100.0, false), Ok((_, Closure::Bridge))), "default: inside-out bridged");
        let mut p = rpos.clone();
        let r = decide_closure(&mut p, &rinv, &ril, 10.0, 100.0, true);
        assert!(matches!(&r, Err(w) if w.starts_with("bridge_volume_not_positive+")), "{r:?}");
        assert_eq!(p, rpos);
    }

    /// Distinct indices are not a positive area: a tetrahedron whose edge 0-1 is split at its midpoint 4 on one side;
    /// the hole 0 4 1 2 closed with the collinear face 0 1 4 is closed, oriented and crosses nothing.
    #[test]
    fn gm4f_zero_area_closure_face_is_refused_when_guarded() {
        let pos: Vec<V3> = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.5, 0.0, 0.0]];
        let kept = vec![[0, 4, 3], [4, 1, 3], [0, 3, 2], [1, 2, 3]];
        let new = vec![[0, 2, 1], [0, 1, 4]];
        let mut all = kept.clone();
        all.extend(new.iter().copied());
        assert!(closed_oriented(&all));
        assert_eq!(closure_check(&pos, &kept, &new), Ok(()), "the default checks accept it");
        assert!(!face_area_ok(&pos, [0, 1, 4]) && face_area_ok(&pos, [0, 2, 1]));
        assert_eq!(guarded_check(&pos, &kept, &[], &new), Err("zero_area"));
    }

    /// A pinch: two tetrahedra meeting at vertex 0 only; closing the second one's face at 0 gives a closed, oriented
    /// surface whose vertex 0 carries two fans.
    #[test]
    fn gm4f_pinched_vertex_is_refused_when_guarded() {
        let pos: Vec<V3> = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
        let t1 = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
        let t2 = [[0, 4, 5], [0, 6, 4], [0, 5, 6], [4, 6, 5]];
        let kept: Vec<[u32; 3]> = t1.iter().chain(&t2[1..]).copied().collect();
        let new = vec![t2[0]];
        let mut all = kept.clone();
        all.extend(new.iter().copied());
        assert!(closed_oriented(&all));
        assert_eq!(closure_check(&pos, &kept, &new), Ok(()));
        assert!(!links_are_disks(&all, &new));
        assert_eq!(guarded_check(&pos, &kept, &[], &new), Err("pinch"));
        // the same face of the second tetrahedron alone: a disk at every vertex
        let alone: Vec<[u32; 3]> = t2[1..].to_vec();
        assert_eq!(guarded_check(&pos, &alone, &[], &new), Ok(()));
    }

    /// GPT-GM4v blocker 1 at the closure level: a separate small tetrahedron (another solid) straddles the U prism's
    /// top inside the polygon, clear of every wall: every triangulation of the top crosses it. Component-local checks
    /// accept the fill; guarded, the fill is refused `crosses_retained` and nothing changes; the same tetrahedron
    /// moved clear: filled. Refusal then success on the same positions gives the fresh result (rollback).
    #[test]
    fn gm4f_fill_through_another_solid_is_refused_atomically() {
        let (upos, uall, ntop) = u_prism();
        let ukept = uall[..uall.len() - ntop].to_vec();
        let ul = boundary_loops(&ukept).unwrap();
        let mut pos = upos.clone();
        let tet = tetra(&mut pos, [[0.4, 0.4, 0.9], [0.6, 0.4, 0.9], [0.5, 0.6, 0.9], [0.5, 0.5, 1.1]]);
        let far = tetra(&mut pos, [[0.4, 0.4, 5.9], [0.6, 0.4, 5.9], [0.5, 0.6, 5.9], [0.5, 0.5, 6.1]]);
        let base = pos.clone();
        let fresh = decide_closure_in(&mut pos.clone(), &ukept, &[], &ul, 0.1, 100.0, true).expect("no other solid: filled");
        assert_eq!(fresh.1, Closure::Fill);
        assert!(crosses_retained(&base, &fresh.0, &tet), "the fill runs through the tetrahedron");
        assert!(!crosses_retained(&base, &fresh.0, &far));
        assert_eq!(
            decide_closure_in(&mut pos, &ukept, &tet, &ul, 0.1, 100.0, true),
            Err("bridge_single_loop+cap_self_intersects+fill_crosses_retained".to_string())
        );
        assert_eq!(pos, base, "atomic refusal");
        assert_eq!(decide_closure_in(&mut pos, &ukept, &far, &ul, 0.1, 100.0, true), Ok(fresh.clone()), "same as fresh");
        // default: other solids are not looked at (unchanged)
        let mut p = base.clone();
        assert_eq!(decide_closure_in(&mut p, &ukept, &tet, &ul, 0.1, 100.0, false), Err("bridge_single_loop+cap_self_intersects".to_string()));
    }

    /// GPT-GM4v finding 3: a fill face sharing ONE corner with its source took the same absent source corner for both
    /// other corners (zero UV area, depending on where its corner list starts); an added source's carry was returned
    /// without re-ordering to the new face's corners.
    #[test]
    fn gm4f_fill_carry_takes_three_distinct_corners_whatever_the_rotation() {
        let gt = [1, 7, 8];
        for t in [[5, 1, 9], [1, 9, 5], [9, 5, 1]] {
            let m = carry_corner_map(t, gt);
            let mut s = m;
            s.sort_unstable();
            assert_eq!(s, [0, 1, 2], "{t:?}: {m:?}");
            for k in 0..3 {
                let want = match t[k] {
                    1 => 0,
                    9 => 1,
                    5 => 2,
                    _ => unreachable!(),
                };
                assert_eq!(m[k], want, "{t:?}");
            }
        }
        // two shared corners: the third takes the source's third (FYM-GM4d's rule, unchanged)
        assert_eq!(carry_corner_map([1, 7, 9], [7, 1, 8]), [1, 0, 2]);
        // an added source: its rows follow this face's corners
        let zg = ZipFace { src: 42, bary: [[0.2, 0.3, 0.5], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] };
        let z = compose_carry([7, 1, 9], [1, 7, 8], zg);
        assert_eq!(z.src, 42);
        assert_eq!(z.bary, [zg.bary[1], zg.bary[0], zg.bary[2]]);
        let zi = compose_carry([5, 1, 9], [1, 7, 8], ZipFace { src: 3, bary: IDENT });
        assert!(zi.bary[0] != zi.bary[1] && zi.bary[1] != zi.bary[2] && zi.bary[0] != zi.bary[2], "{zi:?}");
    }

    /// The stable-volume test: far from the origin a closed cube keeps its volume; a cube missing a face is not
    /// closed, so its sums about two points disagree.
    #[test]
    fn gm4f_volume_is_judged_about_the_solid_not_the_origin() {
        let (pos0, all, top, _) = cube();
        assert!(volume_stable_positive(&pos0, &all));
        let far: Vec<V3> = pos0.iter().map(|p| [p[0] + 1e7, p[1] - 1e7, p[2] + 1e7]).collect();
        assert!(volume_stable_positive(&far, &all));
        let open: Vec<[u32; 3]> = all.iter().enumerate().filter(|(f, _)| !top.contains(f)).map(|(_, t)| *t).collect();
        assert!(!volume_stable_positive(&pos0, &open));
        let inv: Vec<[u32; 3]> = all.iter().map(|t| [t[0], t[2], t[1]]).collect();
        assert!(!volume_stable_positive(&pos0, &inv));
    }
}

/// FYM-GM4g (GPT-GM4fr P1): ambiguous contacts of a guarded closure fail closed. Written UNRUN (source-only lane).
#[cfg(test)]
mod gm4g_tests {
    use super::gm4d_tests::cube;
    use super::gm4f_tests::tetra;
    use super::*;

    /// The unit cube moved by `off` (its top at z = off_z + 1), without its top: kept faces and the one rim loop.
    fn open_cube(off: V3) -> (Vec<V3>, Vec<[u32; 3]>, Vec<Vec<u32>>) {
        let (pos0, all, top, _) = cube();
        let pos: Vec<V3> = pos0.iter().map(|p| add(*p, off)).collect();
        let kept: Vec<[u32; 3]> = all.iter().enumerate().filter(|(f, _)| !top.contains(f)).map(|(_, t)| *t).collect();
        let loops = boundary_loops(&kept).unwrap();
        (pos, kept, loops)
    }

    /// The reviewer's P1 tetrahedron relative to the lid corner `o` = (ox, oy, lid z): apex P = (-1e-13, .25, 5e-13)
    /// just outside the wall x = 0 and above the lid, base A B C at z = -.25 inside the cube.
    fn p1_corners(o: V3) -> [V3; 4] {
        let r = |p: V3| add(p, o);
        [r([0.4, 0.2, -0.25]), r([0.5, 0.25, -0.25]), r([0.6, 0.32, -0.25]), r([-1e-13, 0.25, 5e-13])]
    }

    /// Independent oracle (not a triangle-triangle test): where does each apex-to-base edge meet the lid plane
    /// z = o_z, relative to the lid corner; the crossing is real when that point is strictly inside the unit square.
    fn edges_through_lid(c: [V3; 4], o: V3) -> Vec<(f64, f64)> {
        let p = c[3];
        c[..3]
            .iter()
            .filter_map(|b| {
                let t = (p[2] - o[2]) / (p[2] - b[2]);
                (0.0..=1.0).contains(&t).then(|| (p[0] + t * (b[0] - p[0]) - o[0], p[1] + t * (b[1] - p[1]) - o[1]))
            })
            .collect()
    }

    fn legacy_hits(pos: &[V3], new: &[[u32; 3]], others: &[[u32; 3]]) -> usize {
        let tri = |t: &[u32; 3]| [pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]];
        new.iter().flat_map(|t| others.iter().map(move |u| (t, u))).filter(|(t, u)| crate::diagnose::tritri::tri_tri(tri(t), tri(u))).count()
    }

    /// P1 at the caller, at the origin and translated (16, -32, 8): the tetrahedron's three apex edges cross the lid
    /// INSIDE the square (x about 7e-13 .. 1.1e-12, oracle above), yet Moller's snapping misses every fan and fill
    /// face (legacy count 0). Guarded: fan and fill refused `crosses_retained`, `pos` unchanged; then a far
    /// tetrahedron on the same positions gives exactly the fresh closure (rollback); default ignores others.
    #[test]
    fn gm4g_p1_tip_crossing_just_inside_the_lid_is_refused_also_translated() {
        for off in [[0.0, 0.0, -1.0], [16.0, -32.0, 7.0]] {
            let (mut pos, kept, loops) = open_cube(off);
            let o = add([0.0, 0.0, 1.0], off);
            let c = p1_corners(o);
            let hits = edges_through_lid(c, o);
            assert_eq!(hits.len(), 3, "{off:?}");
            assert!(hits.iter().all(|&(x, y)| x > 0.0 && x < 1.0 && y > 0.0 && y < 1.0), "{off:?}: {hits:?}");
            assert!(c[3][0] < o[0] && c[3][2] > o[2], "the apex is outside the wall and above the lid");
            let tet = tetra(&mut pos, c);
            let far = tetra(&mut pos, [add(c[0], [0.0, 0.0, 9.0]), add(c[1], [0.0, 0.0, 9.0]), add(c[2], [0.0, 0.0, 9.0]), add(c[3], [0.0, 0.0, 9.0])]);
            let base = pos.clone();
            let mut pf = base.clone();
            let fresh = decide_closure_in(&mut pf, &kept, &[], &loops, 0.0, 100.0, true).expect("alone: fanned");
            assert_eq!(fresh.1, Closure::Cap);
            assert_eq!(legacy_hits(&pf, &fresh.0, &tet), 0, "{off:?}: the Moller test alone misses the crossing (the P1 hole)");
            assert!(crosses_retained(&pf, &fresh.0, &tet), "{off:?}: fan");
            let fill = fill_loops(&base, &kept, &loops).expect("the square lid fills");
            assert_eq!(legacy_hits(&base, &fill, &tet), 0, "{off:?}: fill, Moller alone");
            assert!(crosses_retained(&base, &fill, &tet), "{off:?}: fill");
            assert!(!crosses_retained(&pf, &fresh.0, &far) && !crosses_retained(&base, &fill, &far));
            assert_eq!(
                decide_closure_in(&mut pos, &kept, &tet, &loops, 0.0, 100.0, true),
                Err("bridge_single_loop+cap_crosses_retained+fill_crosses_retained".to_string()),
                "{off:?}"
            );
            assert_eq!(pos, base, "{off:?}: atomic refusal");
            assert_eq!(decide_closure_in(&mut pos, &kept, &far, &loops, 0.0, 100.0, true), Ok(fresh.clone()), "{off:?}: rollback");
            let mut p = base.clone();
            assert_eq!(decide_closure_in(&mut p, &kept, &tet, &loops, 0.0, 100.0, false), Ok(fresh), "{off:?}: default unchanged");
        }
    }

    /// Controls over the same lid: a tetrahedron above it touching EXACTLY at a vertex, along an edge, or with a face
    /// lying on it is refused (touching counts, as before); the same one lifted 1e-3 or 1e-9 is a provable gap and
    /// fans as if alone.
    #[test]
    fn gm4g_exact_touches_are_refused_and_provable_gaps_are_not() {
        let off = [0.0, 0.0, -1.0];
        let touch: [(&str, [V3; 4]); 3] = [
            ("vertex", [[0.2, 0.45, 0.5], [0.3, 0.45, 0.5], [0.25, 0.6, 0.5], [0.25, 0.5, 0.0]]),
            ("edge", [[0.2, 0.3, 0.0], [0.3, 0.3, 0.0], [0.25, 0.4, 0.5], [0.25, 0.3, 0.5]]),
            ("face", [[0.2, 0.3, 0.0], [0.3, 0.3, 0.0], [0.25, 0.4, 0.0], [0.25, 0.33, 0.5]]),
        ];
        for (name, c) in touch {
            for lift in [0.0, 1e-9, 1e-3] {
                let (mut pos, kept, loops) = open_cube(off);
                let tet = tetra(&mut pos, c.map(|p| add(p, [0.0, 0.0, lift])));
                let base = pos.clone();
                let fresh = decide_closure_in(&mut base.clone(), &kept, &[], &loops, 0.0, 100.0, true).expect("alone");
                let r = decide_closure_in(&mut pos, &kept, &tet, &loops, 0.0, 100.0, true);
                if lift == 0.0 {
                    assert_eq!(r, Err("bridge_single_loop+cap_crosses_retained+fill_crosses_retained".to_string()), "{name}");
                    assert_eq!(pos, base, "{name}");
                } else {
                    assert_eq!(r, Ok(fresh), "{name} lifted {lift}");
                }
            }
        }
    }

    /// GPT-GM4fr: a zero-area retained face (three distinct collinear corners on x = .25, y = .4) piercing the lid:
    /// Moller skips zero normals, so neither the strip nor the retained test saw it. As another solid's face:
    /// refused; above the lid: accepted. As a kept face of the same component: `self_contact_unsure` sees it.
    #[test]
    fn gm4g_zero_area_retained_face_through_the_lid_is_refused() {
        let off = [0.0, 0.0, -1.0];
        for (z, refused) in [([-0.1, 0.0, 0.1], true), ([0.1, 0.2, 0.3], false)] {
            let (mut pos, kept, loops) = open_cube(off);
            let b = pos.len() as u32;
            pos.extend(z.map(|z| [0.25, 0.4, z]));
            let seg = vec![[b, b + 1, b + 2]];
            let base = pos.clone();
            let mut pf = base.clone();
            let fresh = decide_closure_in(&mut pf, &kept, &[], &loops, 0.0, 100.0, true).expect("alone");
            assert_eq!(legacy_hits(&pf, &fresh.0, &seg), 0, "Moller never reports a zero-area face");
            let r = decide_closure_in(&mut pos, &kept, &seg, &loops, 0.0, 100.0, true);
            if refused {
                assert_eq!(r, Err("bridge_single_loop+cap_crosses_retained+fill_crosses_retained".to_string()));
                assert_eq!(pos, base);
                let fan = &fresh.0;
                let mut k2 = kept.clone();
                k2.extend(seg.iter().copied());
                assert!(self_contact_unsure(&pf, &k2, fan), "same face as a kept one");
                assert!(!self_contact_unsure(&pf, &kept, fan), "without it: nothing unsure");
            } else {
                assert_eq!(r, Ok(fresh));
            }
        }
    }

    /// The pair predicate: semantics pinned. Crossing / exact touch: not apart. Parallel faces 5e-13 apart: PROVED
    /// apart (no tolerance), yet `may_meet` still refuses because Moller snaps them coplanar (union: never fewer
    /// refusals than before). Unit distance: apart. Zero-area: judged, not skipped. Non-finite: not apart.
    #[test]
    fn gm4g_certified_separation_semantics() {
        let a = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]];
        let cross_ = [[0.5, 0.5, -1.0], [0.5, 0.5, 1.0], [1.0, 0.2, 0.0]];
        assert!(!tris_certainly_apart(a, cross_) && may_meet(a, cross_));
        let touch = [[0.5, 0.5, 0.0], [0.5, 0.6, 1.0], [0.6, 0.5, 1.0]];
        assert!(!tris_certainly_apart(a, touch) && !tris_certainly_apart(touch, a));
        let par = a.map(|p| [p[0] * 0.4 + 0.1, p[1] * 0.4 + 0.1, 5e-13]);
        assert!(tris_certainly_apart(a, par), "a provable 5e-13 gap");
        assert!(crate::diagnose::tritri::tri_tri(a, par) && may_meet(a, par), "Moller's tolerance still refuses it");
        let up = cross_.map(|p| [p[0], p[1], p[2] + 5.0]);
        assert!(tris_certainly_apart(a, up) && !may_meet(a, up));
        let seg = [[0.5, 0.5, -1.0], [0.5, 0.5, 0.0], [0.5, 0.5, 1.0]];
        assert!(!crate::diagnose::tritri::tri_tri(a, seg) && !tris_certainly_apart(a, seg) && may_meet(a, seg));
        let seg_up = seg.map(|p| [p[0], p[1], p[2] + 3.0]);
        assert!(tris_certainly_apart(a, seg_up));
        let coplanar_apart = [[3.0, 3.0, 0.0], [4.0, 3.0, 0.0], [3.0, 4.0, 0.0]];
        assert!(tris_certainly_apart(a, coplanar_apart), "in-plane edge normals separate coplanar faces");
        assert!(!tris_certainly_apart(a, [[f64::NAN, 0.0, 0.0], [5.0, 5.0, 5.0], [6.0, 5.0, 5.0]]));
        assert!(!tris_certainly_apart(a, [[f64::INFINITY, 0.0, 0.0], [5.0, 5.0, 5.0], [6.0, 5.0, 5.0]]));
        // translation: the P1 tip against its lid face, moved far, stays undecided-or-crossing, never apart
        for off in [[0.0; 3], [16.0, -32.0, 8.0], [-4096.0, 2048.0, 1024.0]] {
            let lid = [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.5, 0.0]].map(|p| add(p, off));
            let f = [[-1e-13, 0.25, 5e-13], [0.4, 0.2, -0.25], [0.5, 0.25, -0.25]].map(|p| add(p, off));
            assert!(!tris_certainly_apart(lid, f) && !tris_certainly_apart(f, lid), "{off:?}");
        }
    }
}

/// FYM-GM4h: review GPT-GM4gr P1, the shared-vertex contact: the closure ABC of GPT-GM4v's M12 disk with D moved to
/// (0, -1.75, -1) and E = (3, k 2^-57, 5 2^-55). Kept edge DE meets z = 0 at (3, h, 0) / (1 + Ez), h = k 2^-57 -
/// 1.75 x 5 2^-55: k = 36 h = +2^-57, strictly INSIDE ABC (exact-rational oracle,
/// min barycentric 1.16e-18); k = 35 h = 0, on edge
/// AB (a touch); k = 34 h = -2^-57, just outside (apart). ABC shares a vertex with every kept face, so only the
/// shared-vertex test of [`adjacent_crossing`] sees it; its legacy float form reconstructs the hit at y = -2.2e-16 and
/// misses (k = 36). Target: `--lib gm4h`.
#[cfg(test)]
mod gm4h_tests {
    use super::*;

    const A: V3 = [0.0, 0.0, 0.0];
    const B: V3 = [6.0, 0.0, 0.0];
    const C: V3 = [0.0, 6.0, 0.0];
    const D: V3 = [0.0, -1.75, -1.0];
    /// the fan's centroid of the rim A C B
    const G: V3 = [2.0, 2.0, 0.0];

    fn e(k: f64) -> V3 {
        [3.0, k * 2f64.powi(-57), 5.0 * 2f64.powi(-55)]
    }

    /// M12's kept disk BAE, ADE, DBE, CBD, ACD on A B C D `e` (vertices 0..4); its one rim loop is A C B.
    fn disk(e: V3) -> (Vec<V3>, Vec<[u32; 3]>) {
        (vec![A, B, C, D, e], vec![[1, 0, 4], [0, 3, 4], [3, 1, 4], [2, 1, 3], [0, 2, 3]])
    }

    #[test]
    fn gm4h_shared_vertex_crossing_is_found_exactly_at_pair_level() {
        let abc = [A, B, C];
        let e36 = e(36.0);
        assert!(!seg_meets_tri_legacy(D, e36, abc), "the defect: the legacy float test misses DE x ABC");
        assert!(seg_meets_tri_exact(D, e36, abc) && seg_meets_tri(D, e36, abc));
        assert!(seg_meets_tri_exact(e36, D, abc), "reversed segment");
        for s in [2f64.powi(-20), 2f64.powi(30)] {
            let m = |p: V3| scale(p, s);
            assert!(seg_meets_tri_exact(m(D), m(e36), abc.map(m)), "power-of-two scale {s}");
        }
        // the fan face ABG: crossed too (the legacy test happens to see this one)
        assert!(seg_meets_tri_exact(D, e36, [A, B, G]) && seg_meets_tri(D, e36, [A, B, G]));
        // the reverse tests of the same pairs see nothing (BC x ADE, AC x DBE): DE is the only witness
        assert!(!seg_meets_tri_exact(B, C, [A, D, e36]) && !seg_meets_tri_exact(A, C, [D, B, e36]));
        // the pair through adjacent_crossing: ABC as the new face against ADE and DBE
        let pos = vec![A, B, C, D, e36];
        assert_eq!(adjacent_crossing(&pos, &[[0, 3, 4], [0, 1, 2]], 1), Some("touching_cross"));
        assert_eq!(adjacent_crossing(&pos, &[[3, 1, 4], [0, 1, 2]], 1), Some("touching_cross"));
        // k = 35: an exact touch on edge AB (closed sets: counts)
        assert!(seg_meets_tri_exact(D, e(35.0), abc));
        // k = 34: exactly apart (the exact test does not refuse a near miss by itself)
        assert!(!seg_meets_tri_exact(D, e(34.0), abc) && !seg_meets_tri(D, e(34.0), abc));
        assert!(!seg_meets_tri_exact(D, e(34.0), [A, B, G]));
        assert!(seg_meets_tri_legacy(D, e(34.0), [A, B, G]), "the union keeps the legacy test's (conservative) refusal");
    }

    /// Legitimate contacts stay accepted: faces that meet only at their shared vertex (also coplanar, the flat fan
    /// case), faces at an angle across a shared edge; real overlaps beyond the shared vertex are found; degenerate and
    /// non-finite input fail closed.
    #[test]
    fn gm4h_exact_test_keeps_vertex_only_and_shared_edge_contacts() {
        let o = [0.0; 3];
        let t = [o, [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]];
        // vertex-only, not coplanar
        let pos = vec![o, [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [-1.0, 0.0, 1.0], [0.0, -1.0, 1.0]];
        assert!(!seg_meets_tri_exact(pos[1], pos[2], [o, pos[3], pos[4]]) && !seg_meets_tri_exact(pos[3], pos[4], t));
        assert_eq!(adjacent_crossing(&pos, &[[0, 1, 2], [0, 3, 4]], 1), None);
        // vertex-only, coplanar (flat fan neighbours): the exact coplanar branch
        let flat = vec![o, [2.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 2.0, 0.0], [-2.0, 0.0, 0.0], [1.5, 0.2, 0.0], [0.2, 1.5, 0.0]];
        assert_eq!(adjacent_crossing(&flat, &[[0, 1, 2], [0, 3, 4]], 1), None);
        // coplanar, sharing o, overlapping beyond it: found
        assert!(seg_meets_tri_exact(flat[5], flat[6], [o, flat[1], flat[2]]));
        assert_eq!(adjacent_crossing(&flat, &[[0, 1, 2], [0, 5, 6]], 1), Some("touching_cross"));
        // shared edge at a right angle (closed, oriented pair): not a fold, no crossing
        let edge = vec![o, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.0, -1.0]];
        assert_eq!(adjacent_crossing(&edge, &[[0, 1, 2], [1, 0, 3]], 1), None);
        // the gm4d pierce and a tip touch
        assert!(seg_meets_tri_exact([0.5, 0.5, -1.0], [0.5, 0.5, 1.0], t) && seg_meets_tri_exact([0.5, 0.5, 0.0], [0.5, 0.5, 1.0], t));
        assert!(!seg_meets_tri_exact([0.5, 0.5, 1e-300], [0.5, 0.5, 1.0], t), "a tiny exact gap is a gap");
        // fail closed
        assert!(seg_meets_tri_exact([5.0, 5.0, 5.0], [6.0, 5.0, 5.0], [o, [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]), "zero-area triangle");
        assert!(seg_meets_tri_exact([f64::NAN, 0.0, 0.0], [5.0, 5.0, 5.0], t) && seg_meets_tri_exact([f64::INFINITY, 0.0, 0.0], [5.0, 5.0, 5.0], t));
    }

    /// The caller: every guarded choice of `decide_closure_in` (fan first, then the fill ABC) is refused for k = 36
    /// and k = 35, `pos` unchanged (the fan's centroid rolled back); the default (key off) still accepts the fan
    /// (the documented GM4f bypass, unchanged). A clearly safe E = (2, -1, -0.25) (every shared-vertex pair apart in
    /// the oracle) keeps its guarded fan and fill: no blanket refusal.
    #[test]
    fn gm4h_closure_through_a_shared_vertex_crossing_is_refused_and_rolled_back() {
        for k in [36.0, 35.0] {
            let (pos0, kept) = disk(e(k));
            let loops = boundary_loops(&kept).unwrap();
            assert_eq!((loops.len(), loops[0].len()), (1, 3), "k {k}");
            assert_eq!(closure_check(&pos0, &kept, &[[0, 1, 2]]), Ok(()), "k {k}: the strip test sees no pair");
            assert_eq!(guarded_check(&pos0, &kept, &[], &[[0, 1, 2]]), Err("touching_cross"), "k {k}");
            assert_eq!(fill_loops(&pos0, &kept, &loops), Err("touching_cross"), "k {k}");
            let mut pos = pos0.clone();
            assert_eq!(
                decide_closure(&mut pos, &kept, &loops, 0.0, 40.0, true),
                Err("bridge_single_loop+cap_touching_cross+fill_touching_cross".to_string()),
                "k {k}"
            );
            assert_eq!(pos, pos0, "k {k}: atomic, the fan's centroid is gone again");
            let mut pos = pos0.clone();
            let (fan, kind) = decide_closure(&mut pos, &kept, &loops, 0.0, 40.0, false).expect("default unchanged");
            assert_eq!((kind, fan.len(), pos.len()), (Closure::Cap, 3, pos0.len() + 1), "k {k}");
        }
        let (pos0, kept) = disk([2.0, -1.0, -0.25]);
        let loops = boundary_loops(&kept).unwrap();
        assert_eq!(guarded_check(&pos0, &kept, &[], &[[0, 1, 2]]), Ok(()), "safe fill ABC: shared edges AB BC CA and vertex contacts");
        assert_eq!(fill_loops(&pos0, &kept, &loops).map(|f| f.len()), Ok(1));
        let mut pos = pos0.clone();
        let (fan, kind) = decide_closure(&mut pos, &kept, &loops, 0.0, 40.0, true).expect("safe guarded fan");
        assert_eq!((kind, fan.len(), pos.len()), (Closure::Cap, 3, pos0.len() + 1));
    }
}

/// FYM-GM4run: the GM4proof underflow witnesses (orch evidence lane FYM-GM4proof-contact-controls, exact-rational
/// ground truth there) against the actual Rust. R1: a genuinely apart vertex-only pair whose exact half underflows
/// (a^2 below the subnormal range) is refused, a conservative false refusal that scaling by 2^50 removes. R2: a kept
/// face with a subnormal corner P whose edge P-Q truly crosses the new face O B C (exact orient3d(O,B,C,P) = +2^-1076.7,
/// orient3d(O,B,C,Q) < 0, all edge wedges negative) must be found.
#[cfg(test)]
mod gm4run_tests {
    use super::*;

    fn bits(x: [u64; 3]) -> V3 {
        x.map(f64::from_bits)
    }

    fn r2() -> [V3; 5] {
        [
            [0.0; 3],
            bits([0x3fe2788158d6d414, 0xbff1647e7ba615fc, 0xbfe0d31141070e18]),
            bits([0x3ff6554c878c51ec, 0xbfe619ed692d9990, 0xbfe662f2b5f1b11c]),
            bits([0x0000000dbaf0635a, 0x8000000be5ffa4cb, 0x80000008633f3741]),
            bits([0x3fee4eaf09c3ab44, 0xbfea8206f68759ff, 0x3fe43c98691bc6a4]),
        ]
    }

    #[test]
    fn gm4run_r1_underflow_refusal_is_conservative_and_scaling_removes_it() {
        let pair = |a: f64, l: f64| adjacent_crossing(&[[0., 0., 0.], [l, 0., a * l], [0., l, 0.], [0., -a * l, 0.], [l, -a * l, a * l]], &[[0, 3, 4], [0, 1, 2]], 1);
        assert_eq!(pair(1e-170, 1.0), Some("touching_cross"), "exactly apart; a^2 underflows: conservative refusal");
        assert_eq!(pair(f64::from_bits(0x1e60000000000000), 1.0), None, "a = 2^-537: accepted");
        assert_eq!(pair(f64::from_bits(0x1e50000000000000), 1.0), Some("touching_cross"), "a = 2^-538: refused");
        assert_eq!(pair(1e-170, f64::from_bits(0x4310000000000000)), None, "the same pair x 2^50: accepted");
    }

    #[test]
    fn gm4run_r2_crossing_through_a_subnormal_kept_corner_is_found() {
        let [o, b, c, p, q] = r2();
        assert!(p.iter().all(|x| x.abs() < f64::MIN_POSITIVE && *x != 0.0), "P is subnormal");
        let c3 = |x: V3| robust::Coord3D { x: x[0], y: x[1], z: x[2] };
        assert!(robust::orient3d(c3(o), c3(b), c3(c), c3(q)) != 0.0);
        assert!(seg_meets_tri(p, q, [o, b, c]), "P-Q crosses the closed O B C (exact ground truth)");
        assert_eq!(adjacent_crossing(&[o, b, c, p, q], &[[0, 3, 4], [0, 1, 2]], 1), Some("touching_cross"));
        let s = 2f64.powi(10);
        let m = r2().map(|x| scale(x, s));
        assert_eq!(adjacent_crossing(&m, &[[0, 3, 4], [0, 1, 2]], 1), Some("touching_cross"), "x 2^10");
        // the robust flip itself, and the integer half that sees through it
        assert_eq!(robust::orient3d(c3(o), c3(b), c3(c), c3(p)), -1e-323, "robust underflows into the wrong sign");
        assert_eq!(exact_int::orient3d_sign(o, b, c, p), 1, "exact: +2^-1076.7");
        assert!(!on_exact_grid(p[0]) && seg_meets_tri_int(p, q, [o, b, c]));
    }

    /// The caller with R2's pair in the GM4h disk shape (A = O, D = P, E = Q; new fill O B C): refused before and
    /// after (another pair of the disk already gives touching_cross; the default path refuses as self_intersects), so
    /// the R2 miss is reproduced at pair level only, not through `decide_closure_in`.
    #[test]
    fn gm4run_r2_disk_is_refused_by_the_caller_and_rolled_back() {
        let pos0 = r2().to_vec();
        let kept = vec![[1, 0, 4], [0, 3, 4], [3, 1, 4], [2, 1, 3], [0, 2, 3]];
        let loops = boundary_loops(&kept).unwrap();
        assert_eq!(guarded_check(&pos0, &kept, &[], &[[0, 1, 2]]), Err("touching_cross"));
        let mut pos = pos0.clone();
        assert_eq!(decide_closure(&mut pos, &kept, &loops, 0.0, 1e9, true), Err("bridge_single_loop+cap_self_intersects+fill_touching_cross".to_string()));
        assert_eq!(pos, pos0);
        assert_eq!(decide_closure(&mut pos, &kept, &loops, 0.0, 1e9, false), Err("bridge_single_loop+cap_self_intersects".to_string()));
    }

    /// The integer signs are robust's signs wherever robust is exact: random dyadic coordinates on [-8, 8) with
    /// 2^-20 steps (many exact zeros: coplanar and collinear picks) and random full-mantissa ones, 4000 each.
    #[test]
    fn gm4run_integer_signs_agree_with_robust_on_ordinary_coordinates() {
        let mut st = 0x9e3779b97f4a7c15u64;
        let mut rnd = move || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        let (c3, c2) = (|x: V3| robust::Coord3D { x: x[0], y: x[1], z: x[2] }, |x: [f64; 2]| robust::Coord { x: x[0], y: x[1] });
        let sg = |x: f64| (x > 0.0) as i8 - (x < 0.0) as i8;
        let (mut zeros3, mut zeros2) = (0, 0);
        for i in 0..8000 {
            let mut r = || if i < 4000 { ((rnd() % 64) as f64 - 32.0) * 0.25 + ((rnd() % 3) as f64 - 1.0) * 2f64.powi(-20) } else { (rnd() >> 11) as f64 * 2f64.powi(-49) - 8.0 };
            let p: [V3; 4] = std::array::from_fn(|_| [r(), r(), r()]);
            let p = if i % 4 == 0 { [p[0], p[1], p[2], [p[0][0] + p[1][0] - p[2][0], p[0][1] + p[1][1] - p[2][1], p[0][2] + p[1][2] - p[2][2]]] } else { p };
            let s3 = sg(robust::orient3d(c3(p[0]), c3(p[1]), c3(p[2]), c3(p[3])));
            assert_eq!(exact_int::orient3d_sign(p[0], p[1], p[2], p[3]), s3, "case {i}: {p:?}");
            let q = |x: V3| [x[0], x[1]];
            let r2 = if i % 4 == 1 { [2.0 * p[0][0] - p[1][0], 2.0 * p[0][1] - p[1][1]] } else { q(p[3]) };
            let s2 = sg(robust::orient2d(c2(q(p[0])), c2(q(p[1])), c2(r2)));
            assert_eq!(exact_int::orient2d_sign(q(p[0]), q(p[1]), r2), s2, "case {i} 2-D");
            zeros3 += (s3 == 0) as usize;
            zeros2 += (s2 == 0) as usize;
        }
        assert!(zeros3 >= 1000 && zeros2 >= 1000, "the exact-zero cases are exercised: {zeros3} {zeros2}");
    }

    /// The grid: ordinary coordinates are on it (the integer half never runs), tiny ones are not; the integer half
    /// keeps the exact answers of the GM4h contacts at a 2^-1000 scale where robust's signs are void: vertex-only
    /// apart, overlap beyond the shared vertex found, a pierce found, a 1e-300 gap still a gap.
    #[test]
    fn gm4run_integer_half_is_exact_for_tiny_geometry_and_never_runs_on_ordinary_coordinates() {
        for x in [0.0, -0.0, 1.0, -7.25, 1e-80, 2f64.powi(-288), 2f64.powi(-340), 3.0 * 2f64.powi(-340), 1e300, f64::NAN] {
            assert!(on_exact_grid(x), "{x:e}");
        }
        for x in [1e-170, 1e-300, 2f64.powi(-341), f64::from_bits(1), 2f64.powi(-289) + 2f64.powi(-341)] {
            assert!(!on_exact_grid(x), "{x:e}");
        }
        let s = 2f64.powi(-1000);
        let m = |p: V3| scale(p, s);
        let o = [0.0; 3];
        let t = [o, [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]].map(m);
        assert!(!seg_meets_tri_int(m([-1.0, 0.0, 1.0]), m([0.0, -1.0, 1.0]), t), "vertex-only, apart");
        assert!(!seg_meets_tri_int(m([2.0, 0.0, 0.0]), m([0.0, 2.0, 0.0]), [o, [-1.0, 0.0, 1.0], [0.0, -1.0, 1.0]].map(m)));
        assert!(seg_meets_tri_int(m([1.5, 0.2, 0.0]), m([0.2, 1.5, 0.0]), [o, [2.0, 0.0, 0.0], [1.0, 1.0, 0.0]].map(m)), "coplanar overlap");
        assert!(seg_meets_tri_int(m([0.5, 0.5, -1.0]), m([0.5, 0.5, 1.0]), t), "pierce");
        assert!(seg_meets_tri_int(m([0.5, 0.5, 0.0]), m([0.5, 0.5, 1.0]), t), "tip touch");
        let t1 = [o, [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]];
        assert!(!seg_meets_tri_int([0.5, 0.5, 1e-300], [0.5, 0.5, 1.0], t1) && !seg_meets_tri([0.5, 0.5, 1e-300], [0.5, 0.5, 1.0], t1), "1e-300 gap");
        // R1 (exactly apart): the integer half says apart; the union keeps robust's conservative refusal
        let a = 1e-170;
        let (oo, b, c, p, q) = ([0.0; 3], [1.0, 0.0, a], [0.0, 1.0, 0.0], [0.0, -a, 0.0], [1.0, -a, a]);
        assert!(!seg_meets_tri_int(p, q, [oo, b, c]) && !seg_meets_tri_int(b, c, [oo, p, q]));
        assert!(seg_meets_tri(p, q, [oo, b, c]) || seg_meets_tri(b, c, [oo, p, q]));
    }
}

#[cfg(test)]
mod polish14_tests {
    use super::*;

    #[test]
    fn counts_added_only_at_accept_step() {
        let mut rep = SelfShellReport::default();
        // a refused component never calls the commit helper: report stays zero
        assert_eq!((rep.grown_faces, rep.island_faces), (0, 0));
        commit_component_counts(&mut rep, 3, 2);
        commit_component_counts(&mut rep, 4, 0);
        assert_eq!((rep.grown_faces, rep.island_faces), (7, 2));
    }
}
