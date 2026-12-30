//! FYM-UV6: proper-wrap charts (opt-in, `wrap.on` / `fymesher uv --wrap`): few large islands, cut only where the
//! distortion bound demands it, seams routed through hidden and creased edges. Design and measurement:
//! docs/design/UV_UNWRAP_UV6.md.
//!
//! The default pipeline segments first and merges afterwards (split-then-merge); this stage goes the other way: it
//! starts from whole regions and only adds cuts. Every step follows a published method:
//!
//! - Regions: flood fill across non-feature edges (dihedral <= `feature_deg`), so seams sit on the model's creases
//!   (the feature-based charts of Lévy, Petitjean, Ray, Maillot 2002, "Least Squares Conformal Maps for Automatic
//!   Texture Atlas Generation", section 4). Open feature lines do not split anything; only closed crease loops bound
//!   a region. Regions below `min_region_share` of the area join the neighbour they share the longest border with.
//! - Seam cost: every edge costs its length x (1 + `visibility_weight` x visibility) / (1 + `curvature_weight` x
//!   dihedral / 90 degrees). The visibility term follows Seamster (Sheffer and Hart 2002, "Seamster: Inconspicuous
//!   Low-Distortion Texture Seam Layout", IEEE Visualization 2002, section 6: edge weight W(e) = V(e) |e|); the `1 +`
//!   keeps hidden edges from costing nothing, and the curvature discount (seams prefer creases) is this lane's own
//!   choice. Visibility: [`crate::visibility::face_visibility`] (64 sphere directions; Seamster also counts views).
//! - Cut to a disk (Gu, Gortler, Hoppe 2002, "Geometry Images", SIGGRAPH 2002, section 3.2, "Initial cut"): the
//!   region's border loops are joined by cheapest-cost paths (a closed genus-0 region is opened by a cheapest-cost
//!   slit between its two geodesically farthest vertices: a choice of this lane; Gu et al. use two adjacent edges at
//!   the first extremal point); then, for handles, triangles are taken off from a seed face across uncut edges (a
//!   dual spanning tree, most expensive edge first where Gu et al. order by geodesic distance), the edges never
//!   crossed form the cut, and dangling edges are pruned ("while there remains a vertex adjacent to only one edge").
//! - Flatten: exact isometric unrolling when the cut region is developable (FYM-UV4, `param::unroll`), else LSCM
//!   (Lévy et al. 2002), Tutte / Floater when LSCM flips, then ARAP (Liu et al. 2008) with the injective line search.
//! - Cut augmentation while the stretch bound (`max_stretch` L2, `max_stretch_linf` worst triangle, Sander et al.
//!   2001) is broken (Gu et al. 2002, section 3.2, "Iterated cut augmentation"): the chart is mapped by Tutte's
//!   barycentric embedding with its border on a circle (Gu et al. use Floater's shape-preserving weights; "any
//!   protrusion of the mesh experiences high geometric stretch under a Floater parametrization"), a vertex of the
//!   triangle with the largest stretch there is the extremal point, and the cheapest seam-cost path from it to the
//!   current border is added to the cut, at most `max_cuts` times. Before that, interior cone points (angle defect,
//!   Meyer, Desbrun, Schröder, Barr 2003, above `cone_deg`) are cut to first, largest defect first (Seamster section
//!   6.1 selects high-curvature terminal vertices). Gu et al. stop when the stretch grows; here the cuts stop when
//!   the bound is met.
//! - A region that still breaks the bound (or whose map is not valid) is split in two (the pipeline's Voronoi split)
//!   and each part goes through the same steps, up to `split_depth` levels; what is left after that goes back to the
//!   default pipeline (counted in the report as `fallback_faces`).
//!
//! The resulting charts are frozen (never merged or re-routed) and go through the default packing and the exact
//! guarantee check of FYM-UV5: a chart that breaks it there is split like every other chart.

use super::param::{self, ChartMesh, P2};
use super::topo::{Topo, NONE};
use super::{charts, valid, Solved, UvParams};
use crate::math::dot;
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Proper-wrap parameters (FYM-UV6).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WrapParams {
    /// build proper-wrap charts first (what they cannot cover goes through the default pipeline)
    pub on: bool,
    /// an edge between faces whose normals differ by more than this (degrees) is a crease; closed crease loops bound
    /// regions
    pub feature_deg: f64,
    /// a wrap chart's Sander L2 stretch bound (>= 1); above it the chart gets another cut
    pub max_stretch: f64,
    /// a wrap chart's worst-triangle stretch bound (Sander Linf, >= 1; 3.0 chosen on the FYM-UV6 dev half)
    pub max_stretch_linf: f64,
    /// cut-augmentation steps per chart before it is split
    pub max_cuts: usize,
    /// seam cost factor for visible faces (0 = off: no visibility computed)
    pub visibility_weight: f64,
    /// seam cost discount for creased / curved edges
    pub curvature_weight: f64,
    /// regions below this share of the surface area join a neighbour
    pub min_region_share: f64,
    /// halvings of a region that cannot be wrapped within the bounds before its faces go to the default pipeline
    /// (FYM-UV7: 8, was 4 in FYM-UV6; chosen on the FYM-UV6 dev half: scans wrap far more of their area)
    pub split_depth: usize,
    /// ARAP iterations per wrap chart
    pub arap_iters: usize,
    /// an interior vertex whose angle defect exceeds this (degrees) is a cone point: augmentation cuts to it first
    pub cone_deg: f64,
    /// FYM-UV7: faces around singular edges (more than two faces: coincident sheets, duplicated triangles) are joined
    /// pairwise (Guéziec et al. 2001) so each sheet can be one chart; off = such edges are seams (as the default)
    pub pair_singular: bool,
    /// FYM-UV7 topological noise (Guskov and Wood 2001): a handle that fits inside a ball of this radius (share of the
    /// bounding-box diagonal, geodesic over face centroids) is taken out of the wrap regions with the smallest ball
    /// around it (those faces go to the default charts); 0 = off
    pub handle_share: f64,
    /// FYM-UV7 feature-line filter (hysteresis, Lévy et al. 2002 section 3.1): an edge above this dihedral (degrees)
    /// continues a feature line that an edge above `feature_deg` starts; `feature_deg` or more = no hysteresis
    pub feature_lo_deg: f64,
    /// FYM-UV7: a feature line (edges joined at vertices) shorter than this share of the bounding-box diagonal is
    /// dropped (its edges no longer bound regions; 0 = keep every feature edge, as FYM-UV6)
    pub min_line_share: f64,
    /// FYM-UV7: merge adjacent wrap charts (largest shared border first) while the union wraps within the bounds and
    /// the seam gets shorter
    pub merge: bool,
    /// FYM-UV7: cheap merge pre-test: integrated absolute Gaussian curvature (angle defect, degrees) at the shared
    /// border's vertices that become interior; above it the merge is not tried
    pub merge_curv_deg: f64,
    /// FYM-UV7: a merged chart must fill its bounding rectangle at least as well as the worse of its two parts or this
    /// floor (the rule of the default pipeline's merge, whose floor is 0.7): merged nets that pack badly are refused
    pub merge_min_fill: f64,
    /// FYM-UV7v: a merge is refused when the union's bounding-rectangle area exceeds the sum of its two parts' by more
    /// than this factor (a part that already fills its rectangle badly would otherwise pass its floor to the union and
    /// the atlas fill drops; 1e6 = off)
    pub merge_max_bbox_growth: f64,
    /// FYM-UV7: merge attempts (each one a full wrap of the union) per model at most
    pub merge_tries: usize,
    /// FYM-UV7: final islands of at most this many triangles join a neighbouring island when the stretch bound holds
    /// (0 = off)
    pub tiny_faces: usize,
    /// FYM-UV7: when the wrap result has more islands than the default unwrap of the same model, the default result
    /// is returned (and the report says so)
    pub cap_default: bool,
}

impl Default for WrapParams {
    fn default() -> Self {
        WrapParams {
            on: false,
            feature_deg: 60.0,
            max_stretch: 1.15,
            max_stretch_linf: 3.0,
            max_cuts: 16,
            visibility_weight: 2.0,
            curvature_weight: 2.0,
            min_region_share: 0.002,
            split_depth: 8,
            arap_iters: 30,
            cone_deg: 30.0,
            pair_singular: true,
            handle_share: 0.05,
            feature_lo_deg: 40.0,
            min_line_share: 0.05,
            merge: true,
            merge_curv_deg: 90.0,
            merge_min_fill: 0.7,
            merge_max_bbox_growth: 1.1,
            merge_tries: 2000,
            tiny_faces: 2,
            cap_default: true,
        }
    }
}

impl WrapParams {
    pub(crate) fn validate(&self) -> Result<(), String> {
        if !(self.feature_deg.is_finite() && (0.0..=180.0).contains(&self.feature_deg)) {
            return Err(format!("wrap.feature_deg {} outside 0..=180", self.feature_deg));
        }
        for (n, v) in [("wrap.max_stretch", self.max_stretch), ("wrap.max_stretch_linf", self.max_stretch_linf)] {
            if !(v.is_finite() && v >= 1.0) {
                return Err(format!("{n} {v} must be finite and >= 1"));
            }
        }
        for (n, v) in [("wrap.visibility_weight", self.visibility_weight), ("wrap.curvature_weight", self.curvature_weight)] {
            if !(v.is_finite() && (0.0..=1e6).contains(&v)) {
                return Err(format!("{n} {v} outside 0..=1e6"));
            }
        }
        if !(self.cone_deg.is_finite() && (0.0..=360.0).contains(&self.cone_deg)) {
            return Err(format!("wrap.cone_deg {} outside 0..=360", self.cone_deg));
        }
        if !(self.feature_lo_deg.is_finite() && (0.0..=180.0).contains(&self.feature_lo_deg)) {
            return Err(format!("wrap.feature_lo_deg {} outside 0..=180", self.feature_lo_deg));
        }
        if !(self.merge_curv_deg.is_finite() && (0.0..=1e6).contains(&self.merge_curv_deg)) {
            return Err(format!("wrap.merge_curv_deg {} outside 0..=1e6", self.merge_curv_deg));
        }
        if !(self.merge_min_fill.is_finite() && (0.0..=1.0).contains(&self.merge_min_fill)) {
            return Err(format!("wrap.merge_min_fill {} outside 0..=1", self.merge_min_fill));
        }
        if !(self.merge_max_bbox_growth.is_finite() && (1.0..=1e6).contains(&self.merge_max_bbox_growth)) {
            return Err(format!("wrap.merge_max_bbox_growth {} outside 1..=1e6", self.merge_max_bbox_growth));
        }
        if !(self.handle_share.is_finite() && (0.0..=1.0).contains(&self.handle_share)) {
            return Err(format!("wrap.handle_share {} outside 0..=1", self.handle_share));
        }
        if !(self.min_line_share.is_finite() && (0.0..=1.0).contains(&self.min_line_share)) {
            return Err(format!("wrap.min_line_share {} outside 0..=1", self.min_line_share));
        }
        if self.merge_tries > 1_000_000 || self.tiny_faces > 64 {
            return Err("wrap.merge_tries must be <= 1000000, wrap.tiny_faces <= 64".into());
        }
        if !(self.min_region_share.is_finite() && (0.0..=1.0).contains(&self.min_region_share)) {
            return Err(format!("wrap.min_region_share {} outside 0..=1", self.min_region_share));
        }
        if self.max_cuts > 256 || self.split_depth > 16 || self.arap_iters > 1000 {
            return Err("wrap.max_cuts must be <= 256, wrap.split_depth <= 16, wrap.arap_iters <= 1000".into());
        }
        Ok(())
    }
}

/// Counts for the report (present only when `wrap.on`).
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct WrapReport {
    /// regions after crease flood fill and the small-region join
    pub regions: usize,
    /// wrap charts built
    pub charts: usize,
    /// faces in wrap charts
    pub faces: usize,
    /// interior edges cut (seams inside a chart: cut graph + augmentation paths)
    pub cut_edges: usize,
    /// cut-augmentation steps that were kept
    pub augment_cuts: usize,
    /// region halvings (the bound or validity could not be reached with cuts alone)
    pub splits: usize,
    /// wrap charts unrolled exactly (developable)
    pub exact: usize,
    /// faces given back to the default pipeline
    pub fallback_faces: usize,
    /// FYM-UV7: why wrap attempts (regions, split parts, merge unions) ended without a chart: no cut to a disk / the
    /// cut chart not a disk / no valid map / the stretch bound still broken after `max_cuts` (of those: L2 within its
    /// bound, only the worst triangle above)
    pub fail_cut: usize,
    pub fail_disk: usize,
    pub fail_map: usize,
    pub fail_bound: usize,
    pub fail_bound_linf_only: usize,
    /// FYM-UV7: half-edge pairs made across singular edges (`wrap.pair_singular`)
    pub singular_pairs: usize,
    /// FYM-UV7: small handles (topological noise) found / faces around them given to the default charts
    pub handles: usize,
    pub handle_faces: usize,
    /// FYM-UV7: feature edges dropped by the line filter (short or weak lines)
    pub dropped_feature_edges: usize,
    /// FYM-UV7: wrap-chart merges kept / merges tried (full wrap of the union) / merges the curvature pre-test refused
    pub merges: usize,
    pub merge_tries: usize,
    pub merge_refused_curv: usize,
    /// FYM-UV7: share of the surface area in wrap charts of the written atlas (0 when the default was kept)
    pub wrapped_area_share: f64,
    /// FYM-UV7: islands of at most `wrap.tiny_faces` triangles joined into a neighbour (`tiny_merged`) / islands of at
    /// most 2 triangles (fixed, whatever `wrap.tiny_faces` is) left in the written atlas (`tiny_islands`)
    pub tiny_merged: usize,
    pub tiny_islands: usize,
    /// FYM-UV7: charts of the default unwrap of the same model (computed when `wrap.cap_default`)
    pub default_charts: usize,
    /// FYM-UV7: the wrap result had more islands than the default (or failed), so the default result was returned
    pub kept_default: bool,
}

/// Seam cost of edge k of face f (length x visibility factor / curvature discount).
fn edge_cost(t: &Topo, w: &super::UvParams, vis: Option<&[f32]>, f: usize, k: usize) -> f64 {
    let wp = &w.wrap;
    let g = t.adj[f][k];
    let len = t.elen[f][k];
    if g == NONE {
        return len;
    }
    let g = g as usize;
    let v = vis.map_or(0.0, |s| s[f].max(s[g]) as f64);
    let (nf, ng) = (t.normal[f], t.normal[g]);
    let ang = if nf == [0.0; 3] || ng == [0.0; 3] { 0.0 } else { dot(nf, ng).clamp(-1.0, 1.0).acos() };
    let curv = (ang / std::f64::consts::FRAC_PI_2).min(2.0);
    len * (1.0 + wp.visibility_weight * v) / (1.0 + wp.curvature_weight * curv)
}

/// One region's edges in local vertex ids.
struct Graph {
    /// welded vertex per local vertex (sorted)
    verts: Vec<u32>,
    /// interior edges: (local a, local b, cost, length, face index i, face index j) with i < j local face indices
    inner: Vec<(u32, u32, f64, f64, u32, u32)>,
    /// border edges (local a, local b)
    border: Vec<(u32, u32)>,
    /// adjacency over interior edges: (neighbour, edge id)
    adj: Vec<Vec<(u32, u32)>>,
}

fn graph(t: &Topo, faces: &[u32], p: &UvParams, vis: Option<&[f32]>) -> Graph {
    let mut verts: Vec<u32> = faces.iter().flat_map(|&f| t.vid[f as usize]).collect();
    verts.sort_unstable();
    verts.dedup();
    let li = |v: u32| verts.binary_search(&v).expect("region vertex") as u32;
    let fi = |f: u32| faces.binary_search(&f).ok();
    let mut inner = Vec::new();
    let mut border = Vec::new();
    for (i, &f) in faces.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t.vid[f as usize][k], t.vid[f as usize][(k + 1) % 3]);
            let g = t.adj[f as usize][k];
            match (g != NONE).then(|| fi(g)).flatten() {
                Some(j) => {
                    if i < j {
                        inner.push((li(a), li(b), edge_cost(t, p, vis, f as usize, k), t.elen[f as usize][k], i as u32, j as u32));
                    }
                }
                None => border.push((li(a), li(b))),
            }
        }
    }
    let mut adj = vec![Vec::new(); verts.len()];
    for (e, &(a, b, ..)) in inner.iter().enumerate() {
        adj[a as usize].push((b, e as u32));
        adj[b as usize].push((a, e as u32));
    }
    Graph { verts, inner, border, adj }
}

/// Dijkstra over interior edges not yet cut; `w(e)` = edge weight. Returns (dist, parent edge).
fn dijkstra(g: &Graph, src: &[u32], cut: &[bool], w: &dyn Fn(usize) -> f64, stop: &dyn Fn(u32) -> bool) -> (Vec<f64>, Vec<u32>, Option<u32>) {
    let n = g.verts.len();
    let mut d = vec![f64::INFINITY; n];
    let mut par = vec![NONE; n];
    let mut h = BinaryHeap::new();
    for &s in src {
        d[s as usize] = 0.0;
        h.push((Reverse(0u64), Reverse(s)));
    }
    while let Some((Reverse(dk), Reverse(x))) = h.pop() {
        let dx = f64::from_bits(dk);
        if dx > d[x as usize] {
            continue;
        }
        if stop(x) {
            return (d, par, Some(x));
        }
        for &(y, e) in &g.adj[x as usize] {
            if cut[e as usize] {
                continue;
            }
            let nd = dx + w(e as usize);
            if nd < d[y as usize] {
                d[y as usize] = nd;
                par[y as usize] = e;
                h.push((Reverse(nd.to_bits()), Reverse(y)));
            }
        }
    }
    (d, par, None)
}

/// Follows parent edges from `x` back to a source; marks them cut. Returns the number of edges added.
fn trace(g: &Graph, par: &[u32], mut x: u32, cut: &mut [bool]) -> usize {
    let mut n = 0;
    for _ in 0..g.verts.len() {
        let e = par[x as usize];
        if e == NONE {
            break;
        }
        if !cut[e as usize] {
            cut[e as usize] = true;
            n += 1;
        }
        let (a, b, ..) = g.inner[e as usize];
        x = if a == x { b } else { a };
    }
    n
}

/// The initial cut graph. Marks `cut`. (1) Genus-0 part, as in FYM-UV4's cut graph (Gu, Gortler, Hoppe 2002,
/// section 3: cut along shortest paths until the surface is a disk), with the seam cost as the path length: border
/// loops are joined one by one by the cheapest path from the loops already joined; a closed region gets a slit
/// between its geodesically farthest vertices. (2) Handles: tree-cotree on what is left, dangling branches pruned.
fn initial_cut(g: &Graph, nfaces: usize) -> Option<Vec<bool>> {
    let ne = g.inner.len();
    let nv = g.verts.len();
    let mut cut = vec![false; ne];
    let cost = |e: usize| g.inner[e].2;
    if g.border.is_empty() {
        let none = vec![false; ne];
        let len = |e: usize| g.inner[e].3;
        let far = |s: u32| -> u32 {
            let (d, _, _) = dijkstra(g, &[s], &none, &len, &|_| false);
            let mut best = (s, -1.0);
            for (i, &x) in d.iter().enumerate() {
                if x.is_finite() && x > best.1 {
                    best = (i as u32, x);
                }
            }
            best.0
        };
        let a = far(0);
        let b = far(a);
        if a == b {
            return None;
        }
        let (_, par, hit) = dijkstra(g, &[a], &none, &cost, &|x| x == b);
        hit?;
        trace(g, &par, b, &mut cut);
    } else {
        // border loops: union-find over border edges
        let mut uf: Vec<u32> = (0..nv as u32).collect();
        fn find(uf: &mut [u32], mut x: u32) -> u32 {
            while uf[x as usize] != x {
                uf[x as usize] = uf[uf[x as usize] as usize];
                x = uf[x as usize];
            }
            x
        }
        let mut on_b = vec![false; nv];
        for &(a, b) in &g.border {
            on_b[a as usize] = true;
            on_b[b as usize] = true;
            let (ra, rb) = (find(&mut uf, a), find(&mut uf, b));
            if ra != rb {
                uf[ra.max(rb) as usize] = ra.min(rb);
            }
        }
        let loop_of: Vec<u32> = (0..nv as u32).map(|v| if on_b[v as usize] { find(&mut uf, v) } else { NONE }).collect();
        let first = loop_of.iter().copied().find(|&l| l != NONE)?;
        let mut joined = vec![false; nv];
        let mut tree: Vec<u32> = Vec::new();
        tree.extend((0..nv as u32).filter(|&v| loop_of[v as usize] == first));
        let mut done_loop: std::collections::BTreeSet<u32> = std::collections::BTreeSet::from([first]);
        let n_loops = loop_of.iter().filter(|&&l| l != NONE).collect::<std::collections::BTreeSet<_>>().len();
        for _ in 1..n_loops {
            crate::progress::checkpoint();
            let (_, par, hit) = dijkstra(g, &tree, &cut, &cost, &|x| loop_of[x as usize] != NONE && !done_loop.contains(&loop_of[x as usize]));
            let x = hit?;
            let lp = loop_of[x as usize];
            done_loop.insert(lp);
            // path vertices and the new loop join the tree
            let mut cur = x;
            for _ in 0..nv {
                if !joined[cur as usize] {
                    joined[cur as usize] = true;
                    tree.push(cur);
                }
                let e = par[cur as usize];
                if e == NONE {
                    break;
                }
                cut[e as usize] = true;
                let (a, b, ..) = g.inner[e as usize];
                cur = if a == cur { b } else { a };
            }
            for (v, j) in joined.iter_mut().enumerate() {
                if loop_of[v] == lp && !*j {
                    *j = true;
                    tree.push(v as u32);
                }
            }
        }
    }
    let fixed = cut.clone();
    // dual spanning tree (Prim from face 0, most expensive edge first) across interior edges not cut
    let mut fadj: Vec<Vec<u32>> = vec![Vec::new(); nfaces];
    for (e, &(.., i, j)) in g.inner.iter().enumerate() {
        if !cut[e] {
            fadj[i as usize].push(e as u32);
            fadj[j as usize].push(e as u32);
        }
    }
    let mut in_tree = vec![false; ne];
    let mut reached = vec![false; nfaces];
    let mut h: BinaryHeap<(u64, Reverse<u32>)> = BinaryHeap::new();
    reached[0] = true;
    let mut n_reached = 1;
    for &e in &fadj[0] {
        h.push((g.inner[e as usize].2.to_bits(), Reverse(e)));
    }
    while let Some((_, Reverse(e))) = h.pop() {
        let (.., i, j) = g.inner[e as usize];
        let nf = if !reached[i as usize] {
            i
        } else if !reached[j as usize] {
            j
        } else {
            continue;
        };
        reached[nf as usize] = true;
        n_reached += 1;
        in_tree[e as usize] = true;
        for &e2 in &fadj[nf as usize] {
            if !in_tree[e2 as usize] {
                h.push((g.inner[e2 as usize].2.to_bits(), Reverse(e2)));
            }
        }
    }
    if n_reached != nfaces {
        return None;
    }
    for (c, &tr) in cut.iter_mut().zip(&in_tree) {
        if !tr {
            *c = true;
        }
    }
    // prune dangling cut edges (never border edges, never the genus-0 paths)
    let mut deg = vec![0u32; nv];
    for &(a, b) in &g.border {
        deg[a as usize] += 1;
        deg[b as usize] += 1;
    }
    for (e, &(a, b, ..)) in g.inner.iter().enumerate() {
        if cut[e] {
            deg[a as usize] += 1;
            deg[b as usize] += 1;
        }
    }
    let mut q: Vec<u32> = (0..nv as u32).filter(|&v| deg[v as usize] == 1).collect();
    while let Some(v) = q.pop() {
        if deg[v as usize] != 1 {
            continue;
        }
        let Some(&(o, e)) = g.adj[v as usize].iter().find(|&&(_, e)| cut[e as usize]) else { continue };
        if fixed[e as usize] {
            continue;
        }
        cut[e as usize] = false;
        deg[v as usize] -= 1;
        deg[o as usize] -= 1;
        if deg[o as usize] == 1 {
            q.push(o);
        }
    }
    Some(cut)
}

/// FYM-UV7: the wrapped area share of the report: `wrapped / total`, kept inside [0, 1] (0 when there is no area).
pub(super) fn area_share(wrapped: f64, total: f64) -> f64 {
    if total > 0.0 { (wrapped / total).clamp(0.0, 1.0) } else { 0.0 }
}

/// FYM-UV7v: the bounding-rectangle rule of a wrap-chart merge: the union's rectangle may be at most `growth` times
/// the two parts' rectangles together (a part that fills its rectangle badly hands its low fill floor to the union
/// under `merge_min_fill` alone; on quadwild300-bracketinches a 0.74 chart took a 0.05 strip, became 0.09 and the
/// atlas fill fell from 0.43 to 0.23).
pub(super) fn merge_bbox_ok(bbox_union: f64, bbox_a: f64, bbox_b: f64, growth: f64) -> bool {
    bbox_union <= (bbox_a + bbox_b) * growth
}

/// The best valid flat map of a cut chart: (uv, l2, linf, method, exact). Method as in [`Solved`].
/// A flat map: (uv, (L2, Linf), method as in [`Solved`], exact unroll).
type Flat = (Vec<P2>, (f64, f64), u8, bool);

fn flatten(t: &Topo, cm: &ChartMesh, iters: usize, within: &dyn Fn((f64, f64)) -> bool) -> Option<Flat> {
    if let Some((mut uv, err)) = param::unroll(cm) {
        param::normalize_area(cm, &mut uv);
        // a valid unroll inside the bound is kept even when rounding along long sliver fans leaves a mismatch above
        // 1e-6 (CAD tessellations); `exact` reports only the mismatch-free ones
        if valid(cm, &uv) {
            let s = param::stretch(cm, &uv);
            if within(s) {
                return Some((uv, s, 3, err <= 1e-6));
            }
        }
    }
    let mut start = None;
    if let Some(mut uv) = param::lscm(t, cm) {
        param::normalize_area(cm, &mut uv);
        if valid(cm, &uv) {
            start = Some((uv, 1u8));
        }
    }
    if start.is_none() {
        if let Some(mut uv) = param::tutte_local(t, cm) {
            param::normalize_area(cm, &mut uv);
            if valid(cm, &uv) {
                start = Some((uv, 2u8));
            }
        }
    }
    let (uv, method) = start?;
    let s0 = param::stretch(cm, &uv);
    let mut best = (uv, s0);
    if iters > 0 {
        let mut r = param::arap(cm, &best.0, iters);
        param::normalize_area(cm, &mut r);
        let sr = param::stretch(cm, &r);
        let better = if within(sr) == within(s0) { sr.0 < s0.0 } else { within(sr) };
        if better && valid(cm, &r) {
            best = (r, sr);
        }
    }
    Some((best.0, best.1, method, false))
}

/// Per-chart statistics of one wrap attempt.
struct Got {
    cut_edges: usize,
    /// 3D length of the cut edges
    cut_len: f64,
    augments: usize,
    exact: bool,
}

/// FYM-UV7: why a wrap attempt ended without a chart (counted in the report).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fail {
    Cut,
    Disk,
    Map,
    Bound,
    BoundLinfOnly,
}

fn count_fail(rep: &mut WrapReport, f: Fail) {
    match f {
        Fail::Cut => rep.fail_cut += 1,
        Fail::Disk => rep.fail_disk += 1,
        Fail::Map => rep.fail_map += 1,
        Fail::Bound => rep.fail_bound += 1,
        Fail::BoundLinfOnly => {
            rep.fail_bound += 1;
            rep.fail_bound_linf_only += 1;
        }
    }
}

/// Wraps one connected face set: cut graph, flatten, augment. None = not within the bounds after `max_cuts`.
fn try_wrap(t: &Topo, faces: &[u32], p: &UvParams, vis: Option<&[f32]>) -> Result<(Solved, Got), Fail> {
    try_wrap_capped(t, faces, p, vis, f64::INFINITY)
}

/// [`try_wrap`] that gives up (`Fail::Cut`) as soon as the cut is `cut_cap` long or longer. FYM-UV8b: exact for a
/// caller that refuses every result with `cut_len >= cut_cap` (the UV7 chart merge): an augmentation only adds cut
/// edges (`trace` sets, never clears) and the length is summed over the edges in one fixed order, so with
/// round-to-nearest the length never shrinks and no later round can come back under the cap.
fn try_wrap_capped(t: &Topo, faces: &[u32], p: &UvParams, vis: Option<&[f32]>, cut_cap: f64) -> Result<(Solved, Got), Fail> {
    let wp = &p.wrap;
    let within = |s: (f64, f64)| s.0 <= wp.max_stretch && s.1 <= wp.max_stretch_linf;
    if faces.len() == 1 {
        return Err(Fail::Cut);
    }
    let g = graph(t, faces, p, vis);
    let mut cut = initial_cut(&g, faces.len()).ok_or(Fail::Cut)?;
    let mut augments = 0usize;
    // angle defect 2 pi - sum of corner angles (Meyer et al. 2003), meaningful at region-interior vertices
    let mut defect = vec![std::f64::consts::TAU; g.verts.len()];
    for &f in faces {
        let tv = t.vid[f as usize];
        let pts = tv.map(|v| t.pos[v as usize]);
        for k in 0..3 {
            let gv = g.verts.binary_search(&tv[k]).expect("region vertex");
            defect[gv] -= super::dev::corner_angle(pts[k], pts[(k + 1) % 3], pts[(k + 2) % 3]);
        }
    }
    let cone_lim = wp.cone_deg.to_radians();
    let mut on_seam = vec![false; g.verts.len()];
    for &(a, b) in &g.border {
        on_seam[a as usize] = true;
        on_seam[b as usize] = true;
    }
    let cut_len_of = |cut: &[bool]| -> f64 { g.inner.iter().zip(cut).filter(|(_, &c)| c).map(|(e, _)| e.3).sum() };
    for aug in 0..=wp.max_cuts {
        crate::progress::checkpoint();
        if cut_cap.is_finite() && cut_len_of(&cut) >= cut_cap {
            return Err(Fail::Cut);
        }
        for (e, &(a, b, ..)) in g.inner.iter().enumerate() {
            if cut[e] {
                on_seam[a as usize] = true;
                on_seam[b as usize] = true;
            }
        }
        let mut pairs: Vec<(u32, u32)> = g
            .inner
            .iter()
            .enumerate()
            .filter(|(e, _)| cut[*e])
            .map(|(_, &(a, b, ..))| {
                let (x, y) = (g.verts[a as usize], g.verts[b as usize]);
                (x.min(y), x.max(y))
            })
            .collect();
        pairs.sort_unstable();
        let cm = param::chart_with_seams(t, faces, &pairs);
        if !param::local_disk(&cm) {
            return Err(Fail::Disk);
        }
        // no valid map yet (LSCM folds, Tutte collapses protrusions to zero area in floating point) is not the end:
        // the cut is augmented from the Tutte probe as well
        // FYM-UV8: on a large chart the Tutte probe of the next augmentation runs beside the flattening (it does not
        // depend on it; it is used only when this round fails, which most rounds do)
        let tutte_probe = || {
            param::tutte_local(t, &cm).map(|mut u| {
                param::normalize_area(&cm, &mut u);
                u
            })
        };
        let (flat, early_probe) = if aug < wp.max_cuts && cm.nv() >= super::param::ARAP_PAR_MIN_VERTS {
            let (f, pr) = rayon::join(|| flatten(t, &cm, wp.arap_iters, &within), tutte_probe);
            (f, Some(pr))
        } else {
            (flatten(t, &cm, wp.arap_iters, &within), None)
        };
        if flat.as_ref().is_some_and(|f| within(f.1)) {
            let (uv, st, method, exact) = flat.expect("checked above");
            let fill = super::fill_of(&cm, &uv);
            let cut_len: f64 = cut_len_of(&cut);
            let got = Got { cut_edges: pairs.len(), cut_len, augments, exact };
            return Ok((Solved { cm, uv, l2: st.0, linf: st.1, method, fill, frozen: true, axis: false }, got));
        }
        if aug == wp.max_cuts {
            return Err(match flat.as_ref() {
                Some(f) if f.1 .0 <= wp.max_stretch => Fail::BoundLinfOnly,
                Some(_) => Fail::Bound,
                None => Fail::Map,
            });
        }
        // extremal vertex (Gu et al. 2002): the largest triangle stretch under the Tutte map with the border on a
        // circle (protrusions stand out there; the low-distortion map spreads stretch and hides them); the best map
        // when Tutte fails
        let probe = early_probe.unwrap_or_else(tutte_probe);
        let base = probe.as_deref().or(flat.as_ref().map(|f| f.0.as_slice())).ok_or(Fail::Map)?;
        let tl = param::tri_linf(&cm, base);
        let mut score = vec![0.0f64; g.verts.len()];
        for (ti, tr) in cm.tris.iter().enumerate() {
            for &lv in tr {
                let w = cm.verts[lv as usize];
                let gv = g.verts.binary_search(&w).expect("chart vertex");
                score[gv] = score[gv].max(tl[ti]);
            }
        }
        // cone points first (largest angle defect above `cone_deg`), else the largest stretch
        let mut best: Option<(f64, u32)> = None;
        for (v, (&d, &sm)) in defect.iter().zip(&on_seam).enumerate() {
            if !sm && d.abs() > cone_lim && best.is_none_or(|(s, _)| d.abs() > s) {
                best = Some((d.abs(), v as u32));
            }
        }
        if best.is_none() {
            for (v, (&sc, &sm)) in score.iter().zip(&on_seam).enumerate() {
                if sm || sc.is_nan() {
                    continue;
                }
                if best.is_none_or(|(s, _)| sc > s) {
                    best = Some((sc, v as u32));
                }
            }
        }
        let (_, src) = best.ok_or(Fail::Bound)?;
        let cost = |e: usize| g.inner[e].2;
        let seam = on_seam.clone();
        let (_, par, hit) = dijkstra(&g, &[src], &cut, &cost, &|x| seam[x as usize]);
        let hit = hit.ok_or(Fail::Bound)?;
        if trace(&g, &par, hit, &mut cut) == 0 {
            return Err(Fail::Bound);
        }
        augments += 1;
    }
    Err(Fail::Bound)
}

/// FYM-UV7: genus of a connected face set (`mark[f] == stamp` for the set's faces): (2 - chi - boundary loops) / 2.
/// Boundary loops are traced edge by edge (the next border edge at a vertex is found by turning around it through
/// the set's faces), so two loops that touch at a vertex count as two.
fn genus(t: &Topo, fs: &[u32], mark: &[u32], stamp: u32, vstamp: &mut [u32]) -> i64 {
    let (mut nv, mut ne) = (0i64, 0i64);
    let mut border: Vec<(u32, u8)> = Vec::new();
    for &f in fs {
        for k in 0..3 {
            let v = t.vid[f as usize][k];
            if vstamp[v as usize] != stamp {
                vstamp[v as usize] = stamp;
                nv += 1;
            }
            let g = t.adj[f as usize][k];
            if g == NONE || mark[g as usize] != stamp {
                ne += 1;
                border.push((f, k as u8));
            } else if f < g {
                ne += 1;
            }
        }
    }
    border.sort_unstable();
    let mut seen = vec![false; border.len()];
    let mut loops = 0i64;
    for s0 in 0..border.len() {
        if seen[s0] {
            continue;
        }
        loops += 1;
        let mut cur = s0;
        for _ in 0..border.len() {
            seen[cur] = true;
            let (f, k) = border[cur];
            let b = t.vid[f as usize][(k as usize + 1) % 3];
            // turn around b through the set's faces to the border edge that starts at b
            let (mut ef, mut ek) = (f, (k as usize + 1) % 3);
            for _ in 0..64 {
                let g = t.adj[ef as usize][ek];
                if g == NONE || mark[g as usize] != stamp {
                    break;
                }
                let Some(j) = (0..3).find(|&j| t.vid[g as usize][j] == b) else { break };
                (ef, ek) = (g, j);
            }
            match border.binary_search(&(ef, ek as u8)) {
                Ok(n) if !seen[n] => cur = n,
                _ => break,
            }
        }
    }
    let chi = nv - ne + fs.len() as i64;
    (2 - chi - loops) / 2
}

/// FYM-UV7: topological noise. Guskov and Wood 2001, "Topological Noise Removal" (Graphics Interface 2001), sections
/// 1.3, 2.2 and 2.3: a region is grown around a seed face in Dijkstra order over the dual graph inside a small ball;
/// when its genus becomes non-zero a small handle ("tunnel") lies inside, and only handles "completely contained in
/// small regions of the mesh" are taken. Guskov and Wood then cut the mesh and seal the holes; the mesh is not changed
/// here (the WATERTIGHT RULE), so the smallest grown region with a handle is taken out of the wrap regions instead (its
/// faces go to the default charts), which leaves the regions with one handle fewer. Seeds: every eligible face not
/// within half the radius of an earlier seed's ball; a seed is grown again after each handle (as in the paper), at
/// most 64 times. Returns (excluded faces, handles).
fn small_handles(t: &Topo, elig: &[bool], wp: &WrapParams) -> (Vec<bool>, usize) {
    let nf = t.n_faces();
    let mut out = vec![false; nf];
    if wp.handle_share <= 0.0 {
        return (out, 0);
    }
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for q in &t.pos {
        for d in 0..3 {
            lo[d] = lo[d].min(q[d]);
            hi[d] = hi[d].max(q[d]);
        }
    }
    let radius = wp.handle_share * crate::math::dist(lo, hi);
    if !(radius > 0.0) {
        return (out, 0);
    }
    let mut covered = vec![false; nf];
    let mut dist = vec![f64::INFINITY; nf];
    let mut mark = vec![0u32; nf];
    let mut stamp = 0u32;
    let mut vstamp = vec![0u32; t.pos.len()];
    let mut handles = 0usize;
    let mut popped = vec![0u32; nf];
    let mut pstamp = 0u32;
    // the ball around `seed` (dual Dijkstra by centroid distance over eligible faces not taken out), in order
    let ball = |seed: usize, out: &[bool], dist: &mut [f64], popped: &mut [u32], pstamp: &mut u32| -> Vec<(u32, f64)> {
        let mut order: Vec<(u32, f64)> = Vec::new();
        let mut h: BinaryHeap<(Reverse<u64>, Reverse<u32>)> = BinaryHeap::new();
        dist[seed] = 0.0;
        h.push((Reverse(0f64.to_bits()), Reverse(seed as u32)));
        let mut touched = vec![seed as u32];
        *pstamp += 1;
        while let Some((Reverse(dk), Reverse(f))) = h.pop() {
            let d = f64::from_bits(dk);
            if d > dist[f as usize] || popped[f as usize] == *pstamp {
                continue;
            }
            popped[f as usize] = *pstamp;
            order.push((f, d));
            for &g in &t.adj[f as usize] {
                if g == NONE || !elig[g as usize] || out[g as usize] {
                    continue;
                }
                let nd = d + crate::math::dist(t.centroid[f as usize], t.centroid[g as usize]);
                if nd <= radius && nd < dist[g as usize] {
                    if dist[g as usize] == f64::INFINITY {
                        touched.push(g);
                    }
                    dist[g as usize] = nd;
                    h.push((Reverse(nd.to_bits()), Reverse(g)));
                }
            }
        }
        for &f in &touched {
            dist[f as usize] = f64::INFINITY;
        }
        order
    };
    // the smallest prefix of a ball whose genus is above 0 (bisection), or None
    let smallest = |order: &[u32], mark: &mut [u32], vstamp: &mut [u32], stamp: &mut u32| -> Option<usize> {
        let mut genus_of = |n: usize| -> i64 {
            *stamp += 1;
            for &f in &order[..n] {
                mark[f as usize] = *stamp;
            }
            genus(t, &order[..n], mark, *stamp, vstamp)
        };
        if genus_of(order.len()) <= 0 {
            return None;
        }
        let (mut a, mut b) = (1usize, order.len());
        while a < b {
            let m = (a + b) / 2;
            if genus_of(m) > 0 {
                b = m;
            } else {
                a = m + 1;
            }
        }
        Some(b)
    };
    for s in 0..nf {
        if !elig[s] || covered[s] || out[s] {
            continue;
        }
        crate::progress::checkpoint();
        for _again in 0..64 {
            let ob = ball(s, &out, &mut dist, &mut popped, &mut pstamp);
            for &(f, d) in &ob {
                if d <= 0.5 * radius {
                    covered[f as usize] = true;
                }
            }
            let order: Vec<u32> = ob.iter().map(|x| x.0).collect();
            let Some(b) = smallest(&order, &mut mark, &mut vstamp, &mut stamp) else { break };
            // the face that closed the handle is near it: a ball grown from there usually holds a smaller patch
            let mut patch: Vec<u32> = order[..b].to_vec();
            let near = ball(order[b - 1] as usize, &out, &mut dist, &mut popped, &mut pstamp);
            let order2: Vec<u32> = near.iter().map(|x| x.0).collect();
            if let Some(b2) = smallest(&order2, &mut mark, &mut vstamp, &mut stamp) {
                if b2 < patch.len() {
                    patch = order2[..b2].to_vec();
                }
            }
            for &f in &patch {
                out[f as usize] = true;
            }
            handles += 1;
            if out[s] {
                break;
            }
        }
    }
    (out, handles)
}

/// FYM-UV7: the feature edges that bound regions, per (face, edge k), and the number of strong feature edges the
/// line filter dropped. Without the filter (`min_line_share` 0 and `feature_lo_deg` >= `feature_deg`) an edge is a
/// feature when its faces' normals differ by more than `feature_deg` (FYM-UV6). With it (feature detection of Lévy,
/// Petitjean, Ray, Maillot 2002, section 3.1, Algorithm 1: feature curves grown from sharp edges, a curve kept only
/// when longer than `min_feature_length`): edges above `feature_lo_deg` that join at vertices form lines; a line is
/// kept when it holds at least one edge above `feature_deg` (hysteresis: strong edges start a line, weaker ones
/// continue it) and its length reaches `min_line_share` x the bounding-box diagonal (Lévy et al. count edges, 15 by
/// default; a length relative to the model size does not depend on the tessellation density).
pub(super) fn feature_edges(t: &Topo, elig: &[bool], wp: &WrapParams) -> (Vec<[bool; 3]>, usize) {
    let nf = t.n_faces();
    let cos_hi = wp.feature_deg.to_radians().cos();
    let lo_deg = wp.feature_lo_deg.min(wp.feature_deg);
    let cos_lo = lo_deg.to_radians().cos();
    let strong = |f: usize, g: usize| {
        let (a, b) = (t.normal[f], t.normal[g]);
        !(a == [0.0; 3] || b == [0.0; 3] || dot(a, b) >= cos_hi)
    };
    let mut feat = vec![[false; 3]; nf];
    let filter = wp.min_line_share > 0.0 || lo_deg < wp.feature_deg;
    if !filter {
        for f in 0..nf {
            for k in 0..3 {
                let g = t.adj[f][k];
                feat[f][k] = g != NONE && strong(f, g as usize);
            }
        }
        return (feat, 0);
    }
    // candidate edges (f < g, both eligible): (f, k, g, k of g, strong)
    let mut cand: Vec<(u32, u8, u32, u8, bool)> = Vec::new();
    for f in 0..nf {
        if !elig[f] {
            continue;
        }
        for k in 0..3 {
            let g = t.adj[f][k];
            if g == NONE || (g as usize) <= f || !elig[g as usize] {
                continue;
            }
            let (a, b) = (t.normal[f], t.normal[g as usize]);
            if a == [0.0; 3] || b == [0.0; 3] || dot(a, b) >= cos_lo {
                continue;
            }
            let (va, vb) = (t.vid[f][k], t.vid[f][(k + 1) % 3]);
            let tg = t.vid[g as usize];
            let Some(kk) = (0..3).find(|&q| tg[q] == vb && tg[(q + 1) % 3] == va) else { continue };
            cand.push((f as u32, k as u8, g, kk as u8, strong(f, g as usize)));
        }
    }
    // lines: union-find over candidate edges joined at a vertex
    let mut uf: Vec<u32> = (0..cand.len() as u32).collect();
    fn find(uf: &mut [u32], mut x: u32) -> u32 {
        while uf[x as usize] != x {
            uf[x as usize] = uf[uf[x as usize] as usize];
            x = uf[x as usize];
        }
        x
    }
    let mut first = vec![NONE; t.pos.len()];
    for (i, &(f, k, ..)) in cand.iter().enumerate() {
        for v in [t.vid[f as usize][k as usize], t.vid[f as usize][(k as usize + 1) % 3]] {
            if first[v as usize] == NONE {
                first[v as usize] = i as u32;
            } else {
                let (ra, rb) = (find(&mut uf, first[v as usize]), find(&mut uf, i as u32));
                if ra != rb {
                    uf[ra.max(rb) as usize] = ra.min(rb);
                }
            }
        }
    }
    let mut len = vec![0.0f64; cand.len()];
    let mut has_strong = vec![false; cand.len()];
    for (i, &(f, k, .., st)) in cand.iter().enumerate() {
        let r = find(&mut uf, i as u32) as usize;
        len[r] += t.elen[f as usize][k as usize];
        has_strong[r] |= st;
    }
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for q in &t.pos {
        for d in 0..3 {
            lo[d] = lo[d].min(q[d]);
            hi[d] = hi[d].max(q[d]);
        }
    }
    let min_len = wp.min_line_share * crate::math::dist(lo, hi);
    let mut dropped = 0usize;
    for (i, &(f, k, g, kk, st)) in cand.iter().enumerate() {
        let r = find(&mut uf, i as u32) as usize;
        let keep = has_strong[r] && len[r] >= min_len;
        if keep {
            feat[f as usize][k as usize] = true;
            feat[g as usize][kk as usize] = true;
        } else if st {
            dropped += 1;
        }
    }
    (feat, dropped)
}

/// Region ids by crease flood fill over `elig` faces, small regions joined to their longest-border neighbour.
fn regions(t: &Topo, elig: &[bool], wp: &WrapParams, dropped: &mut usize) -> Vec<Vec<u32>> {
    let nf = t.n_faces();
    let (feat, dr) = feature_edges(t, elig, wp);
    *dropped = dr;
    let mut region = vec![u32::MAX; nf];
    let mut n_reg = 0u32;
    for s in 0..nf {
        if !elig[s] || region[s] != u32::MAX {
            continue;
        }
        let mut st = vec![s as u32];
        region[s] = n_reg;
        while let Some(f) = st.pop() {
            for (k, &g) in t.adj[f as usize].iter().enumerate() {
                if g == NONE || !elig[g as usize] || region[g as usize] != u32::MAX || feat[f as usize][k] {
                    continue;
                }
                region[g as usize] = n_reg;
                st.push(g);
            }
        }
        n_reg += 1;
    }
    // join small regions (ascending area, ties by id) into the neighbour with the longest shared border
    let mut area = vec![0.0f64; n_reg as usize];
    for (f, &r) in region.iter().enumerate() {
        if r != u32::MAX {
            area[r as usize] += t.area[f];
        }
    }
    let total: f64 = area.iter().sum();
    let mut uf: Vec<u32> = (0..n_reg).collect();
    fn find(uf: &mut [u32], mut x: u32) -> u32 {
        while uf[x as usize] != x {
            uf[x as usize] = uf[uf[x as usize] as usize];
            x = uf[x as usize];
        }
        x
    }
    let mut order: Vec<u32> = (0..n_reg).filter(|&r| area[r as usize] < wp.min_region_share * total).collect();
    order.sort_by(|&a, &b| area[a as usize].total_cmp(&area[b as usize]).then(a.cmp(&b)));
    if !order.is_empty() {
        // shared border lengths between regions
        let mut shared: std::collections::BTreeMap<(u32, u32), f64> = std::collections::BTreeMap::new();
        for f in 0..nf {
            if region[f] == u32::MAX {
                continue;
            }
            for k in 0..3 {
                let g = t.adj[f][k];
                if g == NONE || (g as usize) < f || region[g as usize] == u32::MAX || region[g as usize] == region[f] {
                    continue;
                }
                let (a, b) = (region[f].min(region[g as usize]), region[f].max(region[g as usize]));
                *shared.entry((a, b)).or_insert(0.0) += t.elen[f][k];
            }
        }
        for r in order {
            let rr = find(&mut uf, r);
            let mut acc: std::collections::BTreeMap<u32, f64> = std::collections::BTreeMap::new();
            for (&(a, b), &l) in &shared {
                let (ra, rb) = (find(&mut uf, a), find(&mut uf, b));
                if ra == rb {
                    continue;
                }
                if ra == rr {
                    *acc.entry(rb).or_insert(0.0) += l;
                } else if rb == rr {
                    *acc.entry(ra).or_insert(0.0) += l;
                }
            }
            if area[rr as usize] >= wp.min_region_share * total {
                continue;
            }
            let Some((&nb, _)) = acc.iter().max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(a.0))) else { continue };
            let (lo, hi) = (rr.min(nb), rr.max(nb));
            uf[hi as usize] = lo;
            area[lo as usize] = area[rr as usize] + area[nb as usize];
        }
    }
    let mut out: Vec<Vec<u32>> = vec![Vec::new(); n_reg as usize];
    for (f, &rg) in region.iter().enumerate() {
        if rg != u32::MAX {
            let r = find(&mut uf, rg);
            out[r as usize].push(f as u32);
        }
    }
    out.retain(|r| !r.is_empty());
    out
}

/// FYM-UV7: per welded vertex, the angle defect (2 pi - corner angles; Meyer et al. 2003) and whether it is interior
/// to the mesh (every edge at it has two faces).
fn vertex_curvature(t: &Topo) -> (Vec<f64>, Vec<bool>) {
    let mut defect = vec![std::f64::consts::TAU; t.pos.len()];
    let mut inner = vec![true; t.pos.len()];
    for f in 0..t.n_faces() {
        let tv = t.vid[f];
        let pts = tv.map(|v| t.pos[v as usize]);
        for k in 0..3 {
            defect[tv[k] as usize] -= super::dev::corner_angle(pts[k], pts[(k + 1) % 3], pts[(k + 2) % 3]);
            if t.adj[f][k] == NONE {
                inner[tv[k] as usize] = false;
                inner[tv[(k + 1) % 3] as usize] = false;
            }
        }
    }
    (defect, inner)
}

/// FYM-UV7: merges adjacent wrap charts. Order: largest shared border first (the greedy pairwise merging of Sander,
/// Snyder, Gortler, Hoppe 2001, "Texture Mapping Progressive Meshes", section 4.1: "We iteratively apply the merge
/// operation with lowest cost"; the cost here is minus the shared border length), in batches of disjoint pairs.
/// Cheap test first (Julius, Kraevoy, Sheffer 2005, "D-Charts", section 3.3, "Merging charts": "Adjacent charts can
/// be merged if the Gaussian curvature along their shared boundary is zero"): the integrated absolute angle defect
/// at the shared border's vertices that become interior must stay within `merge_curv_deg`. Then the real test
/// (Zhou, Snyder, Guo, Shum 2004, "Iso-charts", section 3: small charts are merged "if the parameterization stretch
/// of the merged chart is less than the user specified stretch value"): the union is wrapped again (cut, flatten,
/// augment) and kept when it is within the bounds and its seam (cut length) is shorter than the two charts' seams
/// plus the shared border. At most `merge_tries` wraps; deterministic (pairs by length, ties by chart ids).
fn merge_charts(t: &Topo, p: &UvParams, vis: Option<&[f32]>, charts_in: Vec<(Solved, Got)>, rep: &mut WrapReport) -> Vec<(Solved, Got)> {
    let wp = &p.wrap;
    let nf = t.n_faces();
    let mut slots: Vec<Option<(Solved, Got)>> = charts_in.into_iter().map(Some).collect();
    let (defect, inner_v) = vertex_curvature(t);
    let mut owner = vec![NONE; nf];
    for (c, s) in slots.iter().enumerate() {
        for &f in &s.as_ref().expect("live").0.cm.faces {
            owner[f as usize] = c as u32;
        }
    }
    // vertex -> faces (CSR) for the interior test
    let mut vstart = vec![0u32; t.pos.len() + 1];
    for tv in &t.vid {
        for &v in tv {
            vstart[v as usize + 1] += 1;
        }
    }
    for i in 0..t.pos.len() {
        vstart[i + 1] += vstart[i];
    }
    let mut vfaces = vec![0u32; vstart[t.pos.len()] as usize];
    let mut fill = vstart.clone();
    for (f, tv) in t.vid.iter().enumerate() {
        for &v in tv {
            vfaces[fill[v as usize] as usize] = f as u32;
            fill[v as usize] += 1;
        }
    }
    let mut failed: std::collections::BTreeSet<(u32, u32)> = std::collections::BTreeSet::new();
    let lim = wp.merge_curv_deg.to_radians();
    for _pass in 0..wp.merge_tries.max(1) {
        crate::progress::checkpoint();
        if rep.merge_tries >= wp.merge_tries {
            break;
        }
        // shared border length and vertices per live pair
        let mut shared: std::collections::BTreeMap<(u32, u32), (f64, Vec<u32>)> = std::collections::BTreeMap::new();
        for f in 0..nf {
            let cf = owner[f];
            if cf == NONE {
                continue;
            }
            for k in 0..3 {
                let g = t.adj[f][k];
                if g == NONE || (g as usize) < f {
                    continue;
                }
                let cg = owner[g as usize];
                if cg == NONE || cg == cf {
                    continue;
                }
                let e = shared.entry((cf.min(cg), cf.max(cg))).or_insert((0.0, Vec::new()));
                e.0 += t.elen[f][k];
                e.1.push(t.vid[f][k]);
                e.1.push(t.vid[f][(k + 1) % 3]);
            }
        }
        let mut pairs: Vec<(f64, u32, u32)> = Vec::new();
        for ((a, b), (len, mut vs)) in shared {
            if failed.contains(&(a, b)) {
                continue;
            }
            vs.sort_unstable();
            vs.dedup();
            let mut curv = 0.0;
            for &v in &vs {
                let fs = &vfaces[vstart[v as usize] as usize..vstart[v as usize + 1] as usize];
                if inner_v[v as usize] && fs.iter().all(|&f| owner[f as usize] == a || owner[f as usize] == b) {
                    curv += defect[v as usize].abs();
                }
            }
            if curv > lim {
                failed.insert((a, b));
                rep.merge_refused_curv += 1;
                continue;
            }
            pairs.push((len, a, b));
        }
        pairs.sort_by(|x, y| y.0.total_cmp(&x.0).then((x.1, x.2).cmp(&(y.1, y.2))));
        let mut used = vec![false; slots.len()];
        let mut batch: Vec<(f64, u32, u32)> = Vec::new();
        for &(len, a, b) in &pairs {
            if rep.merge_tries + batch.len() >= wp.merge_tries {
                break;
            }
            if !used[a as usize] && !used[b as usize] {
                used[a as usize] = true;
                used[b as usize] = true;
                batch.push((len, a, b));
            }
        }
        if batch.is_empty() {
            break;
        }
        rep.merge_tries += batch.len();
        // FYM-UV7v: optional trace of every merge attempt and of the atlas fill the live chart set predicts
        // (`FYMESHER_UV_WRAP_TRACE=1`, diagnostics only): per pass the sum of the charts' bounding-rectangle areas
        // against the sum of their UV areas (the atlas fill if every rectangle were packed perfectly), per attempt
        // the same for the two charts and their union
        let trace = std::env::var_os("FYMESHER_UV_WRAP_TRACE").is_some();
        if trace {
            let (mut ua, mut bb) = (0.0, 0.0);
            for (s, _) in slots.iter().flatten() {
                let a = super::uv_area_of(&s.cm, &s.uv);
                ua += a;
                bb += if s.fill > 0.0 { a / s.fill } else { 0.0 };
            }
            eprintln!("wrap.merge pass {} charts {} uv_area {ua:.6e} bbox_area {bb:.6e} predicted_fill {:.4}", rep.merge_tries, slots.iter().flatten().count(), if bb > 0.0 { ua / bb } else { 0.0 });
        }
        let res: Vec<Option<(Solved, Got)>> = batch
            .par_iter()
            .map(|&(len, a, b)| {
                let (sa, ga) = slots[a as usize].as_ref().expect("live");
                let (sb, gb) = slots[b as usize].as_ref().expect("live");
                let mut u: Vec<u32> = sa.cm.faces.iter().chain(&sb.cm.faces).copied().collect();
                u.sort_unstable();
                // FYM-UV8b: a union whose cut reaches the bound below is refused whatever its map: stop it early
                let (s, g) = try_wrap_capped(t, &u, p, vis, ga.cut_len + gb.cut_len + len).ok()?;
                let fill_ok = s.fill >= sa.fill.min(sb.fill).min(wp.merge_min_fill);
                // FYM-UV7v: the union's bounding rectangle may not exceed the two parts' by more than
                // `merge_max_bbox_growth` (a badly filled part would otherwise hand its floor to the union: a 0.74
                // chart + a 0.05 strip gave a 0.09 chart on quadwild300-bracketinches and the atlas fill halved)
                let bbox = |s: &Solved| super::uv_area_of(&s.cm, &s.uv) / s.fill.max(1e-300);
                let bbox_ok = merge_bbox_ok(bbox(&s), bbox(sa), bbox(sb), wp.merge_max_bbox_growth);
                (fill_ok && bbox_ok && g.cut_len < ga.cut_len + gb.cut_len + len).then_some((s, g))
            })
            .collect();
        if trace {
            for (&(len, a, b), r) in batch.iter().zip(&res) {
                let (sa, ga) = slots[a as usize].as_ref().expect("live");
                let (sb, gb) = slots[b as usize].as_ref().expect("live");
                let (aa, ab) = (super::uv_area_of(&sa.cm, &sa.uv), super::uv_area_of(&sb.cm, &sb.uv));
                let base = format!("wrap.merge try charts {a}+{b} faces {}+{} shared {len:.4e} fill {:.3}+{:.3} uv {:.4e}+{:.4e} bbox {:.4e}+{:.4e}", sa.cm.faces.len(), sb.cm.faces.len(), sa.fill, sb.fill, aa, ab, aa / sa.fill.max(1e-300), ab / sb.fill.max(1e-300));
                match r {
                    Some((s, g)) => {
                        let au = super::uv_area_of(&s.cm, &s.uv);
                        eprintln!("{base} -> KEPT fill {:.3} uv {au:.4e} bbox {:.4e} cut {:.4e} < {:.4e}", s.fill, au / s.fill.max(1e-300), g.cut_len, ga.cut_len + gb.cut_len + len);
                    }
                    None => eprintln!("{base} -> refused"),
                }
            }
        }
        for (&(_, a, b), r) in batch.iter().zip(res) {
            match r {
                Some(x) => {
                    for &f in &slots[b as usize].as_ref().expect("live").0.cm.faces {
                        owner[f as usize] = a;
                    }
                    slots[a as usize] = Some(x);
                    slots[b as usize] = None;
                    failed.retain(|&(x, y)| x != a && y != a && x != b && y != b);
                    rep.merges += 1;
                }
                None => {
                    failed.insert((a, b));
                }
            }
        }
    }
    slots.into_iter().flatten().collect()
}

/// Builds the wrap charts on the faces still `free`; their faces are taken (`free` false). Deterministic.
/// FYM-UV8: one node of a region's split tree: its faces (sorted), depth, the wrap attempt (None = not attempted
/// yet) and its parts (None = not split yet).
struct WrapNode {
    fs: Vec<u32>,
    depth: usize,
    res: Option<Result<(Solved, Got), Fail>>,
    kids: Option<Vec<WrapNode>>,
}

/// The parts a failed node is split into, in the order the serial depth-first walk takes them: the connected
/// components of the first half, then those of the second (each sorted).
fn split_kids(t: &Topo, fs: &[u32], local: &mut [u32]) -> Vec<Vec<u32>> {
    let (a, b) = charts::split2(t, fs, local);
    let mut kids = Vec::new();
    for mut part in [a, b] {
        part.sort_unstable();
        kids.extend(charts::components(t, &part, local));
    }
    kids
}

/// FYM-UV8: attempts a node and, when it fails and may split, its parts in parallel; at most `budget` attempts in
/// total (later nodes are left unattempted for the serial walk).
fn wrap_tree(t: &Topo, p: &UvParams, vis: Option<&[f32]>, fs: Vec<u32>, depth: usize, budget: &std::sync::atomic::AtomicUsize) -> WrapNode {
    use std::sync::atomic::Ordering::Relaxed;
    if budget.try_update(Relaxed, Relaxed, |b| b.checked_sub(1)).is_err() {
        return WrapNode { fs, depth, res: None, kids: None };
    }
    let r = try_wrap(t, &fs, p, vis);
    let kids = if r.is_err() && depth < p.wrap.split_depth && fs.len() >= 4 {
        let mut local = vec![NONE; t.n_faces()];
        let parts = split_kids(t, &fs, &mut local);
        Some(parts.into_par_iter().map(|c| wrap_tree(t, p, vis, c, depth + 1, budget)).collect())
    } else {
        None
    };
    WrapNode { fs, depth, res: Some(r), kids }
}

pub(super) fn wrap_charts(t: &Topo, p: &UvParams, free: &mut [bool], vis: Option<&[f32]>, rep: &mut WrapReport) -> Vec<Solved> {
    let wp = &p.wrap;
    let nf = t.n_faces();
    let mut elig: Vec<bool> = free.to_vec();
    let (noise, nh) = small_handles(t, &elig, wp);
    rep.handles = nh;
    for (e, &x) in elig.iter_mut().zip(&noise) {
        if x {
            *e = false;
            rep.handle_faces += 1;
        }
    }
    let mut local = vec![NONE; nf];
    let mut parts: Vec<Vec<u32>> = Vec::new();
    let regs = regions(t, &elig, wp, &mut rep.dropped_feature_edges);
    rep.regions = regs.len();
    for r in regs {
        parts.extend(charts::components(t, &r, &mut local));
    }
    let n_reg = parts.len();
    let done = std::sync::atomic::AtomicUsize::new(0);
    #[allow(clippy::type_complexity)]
    let results: Vec<(Vec<(Solved, Got)>, usize, usize, Vec<Fail>)> = parts
        .par_iter()
        .map_init(
            || vec![NONE; nf],
            |local, r| {
                let mut out = Vec::new();
                let mut fallback = 0usize;
                let mut splits = 0usize;
                let mut fails: Vec<Fail> = Vec::new();
                let bound = 4usize << wp.split_depth.min(16);
                // FYM-UV8: the split tree is attempted in parallel first (at most `bound` attempts), then walked in
                // the serial depth-first order below, which decides what is used; a node the parallel pass did not
                // reach is attempted there
                let budget = std::sync::atomic::AtomicUsize::new(bound);
                let root = {
                    let mut fs = r.clone();
                    fs.sort_unstable();
                    wrap_tree(t, p, vis, fs, 0, &budget)
                };
                let mut stack: Vec<WrapNode> = vec![root];
                for _ in 0..bound {
                    let Some(node) = stack.pop() else { break };
                    let WrapNode { fs, depth, res, kids } = node;
                    let r = res.unwrap_or_else(|| try_wrap(t, &fs, p, vis));
                    if let Err(f) = r {
                        fails.push(f);
                    }
                    match r.ok() {
                        Some(x) => out.push(x),
                        None if depth < wp.split_depth && fs.len() >= 4 => {
                            splits += 1;
                            let kids = kids.unwrap_or_else(|| split_kids(t, &fs, local).into_iter().map(|c| WrapNode { fs: c, depth: depth + 1, res: None, kids: None }).collect());
                            stack.extend(kids.into_iter().rev());
                        }
                        None => fallback += fs.len(),
                    }
                }
                fallback += stack.iter().map(|n| n.fs.len()).sum::<usize>();
                crate::progress::tick(done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1, n_reg);
                (out, fallback, splits, fails)
            },
        )
        .collect();
    let mut all: Vec<(Solved, Got)> = Vec::new();
    for (out, fb, sp, fails) in results {
        rep.fallback_faces += fb;
        rep.splits += sp;
        for f in fails {
            count_fail(rep, f);
        }
        all.extend(out);
    }
    if wp.merge && all.len() > 1 {
        crate::progress::stage("uv.charts.wrap.merge");
        all = merge_charts(t, p, vis, all, rep);
    }
    let mut sol = Vec::new();
    for (s, got) in all {
        rep.charts += 1;
        rep.faces += s.cm.faces.len();
        rep.cut_edges += got.cut_edges;
        rep.augment_cuts += got.augments;
        rep.exact += got.exact as usize;
        for &f in &s.cm.faces {
            free[f as usize] = false;
        }
        sol.push(s);
    }
    sol
}

/// FYM-UV7: attaches face `f` to chart `s` across the edges it shares with it: the shared corners take the chart's
/// UVs, a corner not shared gets a new UV vertex placed so that the triangle keeps its 3D shape (scaled to the shared
/// UV edge: conformal, as an unfolding step of [`param::unroll`]). Kept only when the chart stays a disk, its map
/// valid (no flip, no overlap) and its stretch within `bound` (L2, Linf) or not above the chart's own.
fn attach(t: &Topo, s: &Solved, f: u32, bound: (f64, f64)) -> Option<Solved> {
    let tv = t.vid[f as usize];
    // local corner ids of the chart faces next to f, per edge of f
    let mut loc: [Option<u32>; 3] = [None; 3];
    let mut hinge = None;
    for k in 0..3 {
        let g = t.adj[f as usize][k];
        if g == NONE {
            continue;
        }
        let Some(i) = s.cm.faces.iter().position(|&x| x == g) else { continue };
        let (a, b) = (tv[k], tv[(k + 1) % 3]);
        let tr = s.cm.tris[i];
        let la = (0..3).map(|c| tr[c]).find(|&l| s.cm.verts[l as usize] == a)?;
        let lb = (0..3).map(|c| tr[c]).find(|&l| s.cm.verts[l as usize] == b)?;
        for (c, l) in [(k, la), ((k + 1) % 3, lb)] {
            match loc[c] {
                None => loc[c] = Some(l),
                Some(x) if x == l => {}
                // the two chart neighbours disagree on this corner (a seam meets here): use the first hinge only
                Some(_) => return attach_one(t, s, f, bound, hinge?),
            }
        }
        hinge.get_or_insert((k, la, lb));
    }
    let h = hinge?;
    if loc.iter().all(|l| l.is_some()) {
        let tri = loc.map(|l| l.expect("set"));
        return extend(t, s, f, tri, None, bound);
    }
    attach_one(t, s, f, bound, h)
}

/// One hinge edge (edge k of f, chart local ids of its two corners): the third corner gets a new UV vertex.
fn attach_one(t: &Topo, s: &Solved, f: u32, bound: (f64, f64), (k, la, lb): (usize, u32, u32)) -> Option<Solved> {
    let tv = t.vid[f as usize];
    let [pa, pb, pc] = [tv[k], tv[(k + 1) % 3], tv[(k + 2) % 3]].map(|v| t.pos[v as usize]);
    let (ua, ub) = (s.uv[la as usize], s.uv[lb as usize]);
    let ab = crate::math::sub(pb, pa);
    let ac = crate::math::sub(pc, pa);
    let l3 = crate::math::norm(ab);
    let l2 = ((ub[0] - ua[0]).powi(2) + (ub[1] - ua[1]).powi(2)).sqrt();
    if !(l3 > 0.0 && l2 > 0.0) {
        return None;
    }
    let x = dot(ac, ab) / l3;
    let y = crate::math::norm(crate::math::cross(ab, ac)) / l3;
    let sc = l2 / l3;
    let d = [(ub[0] - ua[0]) / l2, (ub[1] - ua[1]) / l2];
    let n = [-d[1], d[0]];
    let uc = [ua[0] + sc * (x * d[0] + y * n[0]), ua[1] + sc * (x * d[1] + y * n[1])];
    let mut tri = [0u32; 3];
    tri[k] = la;
    tri[(k + 1) % 3] = lb;
    tri[(k + 2) % 3] = s.cm.nv() as u32;
    extend(t, s, f, tri, Some((tv[(k + 2) % 3], uc)), bound)
}

fn extend(t: &Topo, s: &Solved, f: u32, tri: [u32; 3], new_v: Option<(u32, P2)>, bound: (f64, f64)) -> Option<Solved> {
    let one = ChartMesh::new(t, &[f]);
    let mut cm = ChartMesh { faces: s.cm.faces.clone(), verts: s.cm.verts.clone(), tris: s.cm.tris.clone(), frame: s.cm.frame.clone(), area3: s.cm.area3.clone() };
    let mut uv = s.uv.clone();
    if let Some((v, q)) = new_v {
        cm.verts.push(v);
        uv.push(q);
    }
    let at = cm.faces.partition_point(|&x| x < f);
    cm.faces.insert(at, f);
    cm.tris.insert(at, tri);
    cm.frame.insert(at, one.frame[0]);
    cm.area3.insert(at, one.area3[0]);
    if !param::local_disk(&cm) || !valid(&cm, &uv) {
        return None;
    }
    let (l2, linf) = param::stretch(&cm, &uv);
    if !((l2 <= bound.0 || l2 <= s.l2) && (linf <= bound.1 || linf <= s.linf)) {
        return None;
    }
    let fill = super::fill_of(&cm, &uv);
    Some(Solved { cm, uv, l2, linf, method: s.method, fill, frozen: s.frozen, axis: s.axis })
}

/// FYM-UV7: islands of at most `wrap.tiny_faces` triangles join neighbouring charts (each of their faces attached
/// by [`attach`], to the neighbour with the longest shared border first, ties by chart index); an island is taken
/// apart only when every one of its faces finds a chart. Charts laid out axis-aligned are not extended. Returns the
/// number of islands absorbed. Deterministic (charts in order).
pub(super) fn absorb_tiny(t: &Topo, p: &UvParams, sol: &mut Vec<Solved>) -> usize {
    let wp = &p.wrap;
    if wp.tiny_faces == 0 {
        return 0;
    }
    let bound = (wp.max_stretch.max(p.max_stretch), wp.max_stretch_linf.max(p.max_stretch_linf));
    let nf = t.n_faces();
    let mut owner = vec![NONE; nf];
    for (c, s) in sol.iter().enumerate() {
        for &f in &s.cm.faces {
            owner[f as usize] = c as u32;
        }
    }
    let mut slots: Vec<Option<Solved>> = std::mem::take(sol).into_iter().map(Some).collect();
    let mut absorbed = 0usize;
    for c in 0..slots.len() {
        crate::progress::checkpoint();
        let Some(s) = slots[c].as_ref() else { continue };
        if s.cm.faces.len() > wp.tiny_faces {
            continue;
        }
        let faces = s.cm.faces.clone();
        // tentative: (chart, new chart) per step, applied only when all faces found a chart
        let mut tent: std::collections::BTreeMap<u32, Solved> = std::collections::BTreeMap::new();
        let mut placed = vec![false; faces.len()];
        for _round in 0..faces.len() {
            for (i, &f) in faces.iter().enumerate() {
                if placed[i] {
                    continue;
                }
                // neighbour charts by shared length (a face placed earlier counts as its chart)
                let mut nb: Vec<(f64, u32)> = Vec::new();
                for k in 0..3 {
                    let g = t.adj[f as usize][k];
                    if g == NONE {
                        continue;
                    }
                    let og = faces.iter().position(|&x| x == g).map_or(owner[g as usize], |j| if placed[j] { owner_tent(&tent, g) } else { NONE });
                    if og == NONE || og == c as u32 {
                        continue;
                    }
                    match nb.iter_mut().find(|x| x.1 == og) {
                        Some(x) => x.0 += t.elen[f as usize][k],
                        None => nb.push((t.elen[f as usize][k], og)),
                    }
                }
                nb.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
                for &(_, o) in &nb {
                    let base = match tent.get(&o) {
                        Some(x) => x,
                        None => match slots[o as usize].as_ref() {
                            Some(x) => x,
                            None => continue,
                        },
                    };
                    if base.axis || base.cm.faces.len() <= wp.tiny_faces {
                        continue;
                    }
                    if let Some(n) = attach(t, base, f, bound) {
                        tent.insert(o, n);
                        placed[i] = true;
                        break;
                    }
                }
            }
        }
        if placed.iter().all(|&x| x) {
            for (o, n) in tent {
                for &f in &n.cm.faces {
                    owner[f as usize] = o;
                }
                slots[o as usize] = Some(n);
            }
            slots[c] = None;
            absorbed += 1;
        }
    }
    *sol = slots.into_iter().flatten().collect();
    absorbed
}

/// The tentative chart that holds face `g` (a face of the island being absorbed), else NONE.
fn owner_tent(tent: &std::collections::BTreeMap<u32, Solved>, g: u32) -> u32 {
    tent.iter().find(|(_, s)| s.cm.faces.binary_search(&g).is_ok()).map_or(NONE, |(&o, _)| o)
}

