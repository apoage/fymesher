//! S1c: handle closing (M3 rework-1, V-FYMESHER-M3 MUST (M1)).
//!
//! A cleaned HIGH can carry many handles (the crate's slat gaps: genus ~81; the cooler's: ~30). A closed 2-manifold of
//! genus g needs at least ~4 g triangles (Euler), so no remesher reaches a 96-triangle budget on such a mesh; the project's
//! voxel lane closes them by voxelising. This stage does the same, as a morphological closing on a voxel grid, and then
//! puts the closed surface back on the HIGH wherever the HIGH is there:
//! 1. mark the cells the surface passes through; dilate the marks by r cells (6-neighbour steps);
//! 2. flood the outside from the grid border through unmarked cells; dilate the outside by r cells (the closing: the
//!    surface comes back where it was, gaps narrower than ~2 r + 1 cells stay filled);
//! 3. make the solid well-composed (no two cells touching only along an edge or at a corner) so its boundary is a
//!    2-manifold, then take the boundary faces as quads (split into triangles);
//! 4. smooth (Taubin) and project each vertex onto the HIGH when the nearest HIGH point is within `project_cells` cells
//!    and its normal agrees; vertices over a filled gap stay on the smoothed voxel surface.
//!
//! The radius r grows (1, 2, ..) until the closed surface's Euler characteristic is within the trigger or `max_close`
//! is reached. The stage runs (mode auto) when the input has open boundary edges, or |chi - 2 x components| >
//! `chi_trigger` and (when the caller passes the smallest LOD budget and `tris_per_handle` > 0) the handles would cost
//! more than that budget at `tris_per_handle` triangles each. FYM-Q4 size rule (`noise_quad_edges` > 0): on a closed
//! input past `chi_trigger` that the budget trigger leaves alone, the tunnels narrower than `noise_quad_edges` quad edges at the smallest budget are
//! closed (radius capped by that width) and the larger handles kept; the closing is used only if it removed a handle.
//! Own code (morphological closing + well-composed voxel boundary are textbook; no code copied).

use crate::bvh::Bvh;
use crate::math::*;
use crate::mesh::{ekey, TriMesh};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct CloseParams {
    /// Off / auto (run when the trigger fires) / always.
    pub mode: String,
    /// Cell size as a fraction of the bounding-box diagonal.
    pub cell_rel: f64,
    /// Upper bound on cells per axis (the cell grows when the box would need more).
    pub max_cells_axis: usize,
    /// First and last closing radius tried (cells).
    pub min_close: usize,
    pub max_close: usize,
    /// Run when |chi - 2 x components| > this (each handle lowers chi by 2), or when the input has boundary edges.
    pub chi_trigger: i64,
    /// Budget-aware trigger (used when the caller passes the smallest LOD budget): run only when the handles would
    /// cost more than that budget at this many triangles each (a genus-6 shotgun at 500 triangles keeps its holes; a
    /// genus-81 crate at 96 closes). 0 = the plain chi trigger.
    pub tris_per_handle: f64,
    /// FYM-Q4 size rule (mode auto, closed input with |chi - 2 c| > `chi_trigger` that the budget trigger leaves alone,
    /// smallest LOD budget known): close the
    /// tunnels narrower than this many quad edges at that budget (topological noise at that level: Wood, Hoppe,
    /// Desbrun, Schroeder 2004; Guskov & Wood 2001) and keep the larger handles. Quad edge = sqrt(2 x area / budget);
    /// the tunnel size is the voxel closing's: radius r (<= `max_close`) fills gaps up to ~2 r + 1 cells. The closing
    /// is kept only when it removed a handle; else the input goes on unchanged. 0 = off (left out of the JSON while 0).
    #[serde(skip_serializing_if = "is_zero")]
    pub noise_quad_edges: f64,
    /// Size rule guard (FYM-Q4, chosen on the dev set): run only when the quad edge is at least this many closing cells.
    /// Below it the voxel surface is coarser than the quad level and the closing costs more shape than the handles
    /// do (dev: every cell under 2 lost 1.9 - 2.6 dB of visible error; every cell from 2.26 up won or tied but one).
    /// Left out of the JSON while at its default 2.
    #[serde(skip_serializing_if = "is_two")]
    pub noise_min_cell_ratio: f64,
    pub taubin_iters: usize,
    /// Vertices move onto the HIGH when the nearest HIGH point is within this many cells and its face normal agrees
    /// (cos >= `project_normal_min`).
    pub project_cells: f64,
    pub project_normal_min: f64,
    pub project_rounds: usize,
    /// FYM-Q8 skin guard: the closing is dropped (the input goes on unchanged) when the closed surface has more than
    /// this many times the input's area. A hole wider than the closing radius lets the outside flood in, so the solid is
    /// only the surface dilated by r cells and its boundary a thin double-walled skin of ~2x the area (open hollow scan
    /// si-helen-keller-bust: 1.89x; every other closing on the PG9 set: <= 1.0x); quads fold between the skin's walls.
    /// 0 = off (the closing before FYM-Q8). Left out of the JSON while at its default 1.5.
    #[serde(skip_serializing_if = "is_skin_default")]
    pub skin_max_area_ratio: f64,
}

/// FYM-Q8: default of `CloseParams::skin_max_area_ratio`.
pub const SKIN_MAX_AREA_RATIO: f64 = 1.5;

fn is_skin_default(x: &f64) -> bool {
    *x == SKIN_MAX_AREA_RATIO
}

fn is_zero(x: &f64) -> bool {
    *x == 0.0
}

fn is_two(x: &f64) -> bool {
    *x == 2.0
}

impl Default for CloseParams {
    fn default() -> Self {
        CloseParams {
            mode: "auto".into(),
            cell_rel: 0.006,
            max_cells_axis: 320,
            min_close: 1,
            max_close: 3,
            chi_trigger: 6,
            tris_per_handle: 40.0,
            noise_quad_edges: 0.0,
            noise_min_cell_ratio: 2.0,
            taubin_iters: 6,
            project_cells: 1.5,
            project_normal_min: 0.3,
            project_rounds: 3,
            skin_max_area_ratio: SKIN_MAX_AREA_RATIO,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct CloseStats {
    pub triggered: bool,
    pub chi_in: i64,
    pub components_in: usize,
    pub boundary_edges_in: usize,
    pub cell: f64,
    pub dims: [usize; 3],
    pub radius: usize,
    pub tries: Vec<(usize, i64)>,
    pub well_composed_fills: usize,
    pub faces_out: usize,
    pub chi_out: i64,
    pub components_out: usize,
    pub boundary_edges_out: usize,
    pub projected_share: f64,
    pub seconds: f64,
    /// FYM-Q4 size rule, when it was evaluated (left out of the JSON otherwise).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size_rule: Option<SizeRuleStats>,
    /// FYM-Q8: area of the closed surface / area of the input when the skin guard dropped the closing (left out of the
    /// JSON otherwise; `triggered` is then false).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skin_area_ratio: Option<f64>,
}

/// What the size rule (`noise_quad_edges`) measured and decided.
#[derive(Clone, Debug, Default, Serialize)]
pub struct SizeRuleStats {
    /// Smallest LOD budget (triangles) and the quad edge length it gives: sqrt(2 x area / budget).
    pub budget: usize,
    pub quad_edge: f64,
    /// Gap width below which a tunnel counts as noise: `noise_quad_edges` x quad edge.
    pub noise_width: f64,
    /// Largest closing radius (cells) allowed by that width and `max_close`; 0 = nothing that small can be closed, or
    /// the quad edge is under `noise_min_cell_ratio` cells (the guard).
    pub radius_max: usize,
    /// Handles (|chi - 2 x components| / 2) before and after; closed = the closing was kept.
    pub handles_in: usize,
    pub handles_out: usize,
    pub closed: bool,
}

/// Euler characteristic, edge-connected components and boundary edges of a triangle mesh (unreferenced vertices are not
/// counted).
pub fn topology_numbers(m: &TriMesh) -> (i64, usize, usize) {
    let mut ec: HashMap<(u32, u32), u32> = HashMap::new();
    for t in &m.triangles {
        for k in 0..3 {
            *ec.entry(ekey(t[k], t[(k + 1) % 3])).or_default() += 1;
        }
    }
    let mut used = vec![false; m.n_verts()];
    let mut dsu = crate::edges::Dsu::new(m.n_verts());
    for t in &m.triangles {
        for k in 0..3 {
            used[t[k] as usize] = true;
            dsu.union(t[k], t[(k + 1) % 3]);
        }
    }
    let nv = used.iter().filter(|&&u| u).count();
    let mut roots: Vec<u32> = (0..m.n_verts() as u32).filter(|&v| used[v as usize]).map(|v| dsu.find(v)).collect();
    roots.sort_unstable();
    roots.dedup();
    let bnd = ec.values().filter(|&&c| c == 1).count();
    (nv as i64 - ec.len() as i64 + m.n_faces() as i64, roots.len(), bnd)
}

struct Grid {
    lo: V3,
    cell: f64,
    d: [usize; 3],
}
impl Grid {
    #[inline]
    fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        (z * self.d[1] + y) * self.d[0] + x
    }
    #[inline]
    fn cell_of(&self, p: V3) -> [usize; 3] {
        let mut c = [0usize; 3];
        for k in 0..3 {
            c[k] = (((p[k] - self.lo[k]) / self.cell).floor().max(0.0) as usize).min(self.d[k] - 1);
        }
        c
    }
    fn n(&self) -> usize {
        self.d[0] * self.d[1] * self.d[2]
    }
    fn coords(&self, i: usize) -> [usize; 3] {
        let x = i % self.d[0];
        let y = (i / self.d[0]) % self.d[1];
        [x, y, i / (self.d[0] * self.d[1])]
    }
}

/// 6-neighbour dilation of `set` by r steps.
fn dilate(g: &Grid, set: &mut [bool], r: usize) {
    for _ in 0..r {
        let cur = set.to_vec();
        for i in 0..g.n() {
            if cur[i] {
                continue;
            }
            let [x, y, z] = g.coords(i);
            let hit = (x > 0 && cur[i - 1])
                || (x + 1 < g.d[0] && cur[i + 1])
                || (y > 0 && cur[i - g.d[0]])
                || (y + 1 < g.d[1] && cur[i + g.d[0]])
                || (z > 0 && cur[i - g.d[0] * g.d[1]])
                || (z + 1 < g.d[2] && cur[i + g.d[0] * g.d[1]]);
            if hit {
                set[i] = true;
            }
        }
    }
}

/// Make the solid well-composed: fill the empty cells of every 2 x 2 x 2 block whose solid cells or empty cells are
/// not face-connected inside the block (covers the edge and corner critical configurations and their complements).
/// Returns cells filled.
fn well_compose(g: &Grid, solid: &mut [bool]) -> usize {
    let mut filled = 0;
    // the 8 corners of a block and their face adjacency inside the block
    let off: [[usize; 3]; 8] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
    let connected = |mask: u8, want: bool| -> bool {
        // cells k with bit == want must form one face-connected set (k ^ 1, k ^ 2, k ^ 4 are the face neighbours)
        let members: Vec<usize> = (0..8).filter(|&k| ((mask >> k) & 1 == 1) == want).collect();
        if members.len() <= 1 {
            return true;
        }
        let mut seen = 1u8 << members[0];
        let mut stack = vec![members[0]];
        while let Some(k) = stack.pop() {
            for b in [1usize, 2, 4] {
                let j = k ^ b;
                if ((mask >> j) & 1 == 1) == want && (seen >> j) & 1 == 0 {
                    seen |= 1 << j;
                    stack.push(j);
                }
            }
        }
        members.iter().all(|&k| (seen >> k) & 1 == 1)
    };
    let mut bad_table = [false; 256];
    for (mask, b) in bad_table.iter_mut().enumerate() {
        *b = !connected(mask as u8, true) || !connected(mask as u8, false);
    }
    for _ in 0..64 {
        let mut changed = 0;
        for z in 0..g.d[2] - 1 {
            for y in 0..g.d[1] - 1 {
                for x in 0..g.d[0] - 1 {
                    let mut mask = 0u8;
                    for (k, o) in off.iter().enumerate() {
                        if solid[g.idx(x + o[0], y + o[1], z + o[2])] {
                            mask |= 1 << k;
                        }
                    }
                    if bad_table[mask as usize] {
                        for o in &off {
                            let i = g.idx(x + o[0], y + o[1], z + o[2]);
                            if !solid[i] {
                                solid[i] = true;
                                changed += 1;
                            }
                        }
                    }
                }
            }
        }
        filled += changed;
        if changed == 0 {
            break;
        }
    }
    filled
}

/// Boundary of a voxel solid as a triangle mesh (two triangles per boundary face, outward).
fn boundary_mesh(g: &Grid, solid: &[bool]) -> TriMesh {
    let mut vid: HashMap<[usize; 3], u32> = HashMap::new();
    let mut pos: Vec<V3> = Vec::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();
    let mut vert = |c: [usize; 3], pos: &mut Vec<V3>| -> u32 {
        *vid.entry(c).or_insert_with(|| {
            pos.push([g.lo[0] + c[0] as f64 * g.cell, g.lo[1] + c[1] as f64 * g.cell, g.lo[2] + c[2] as f64 * g.cell]);
            (pos.len() - 1) as u32
        })
    };
    for i in 0..g.n() {
        if !solid[i] {
            continue;
        }
        let [x, y, z] = g.coords(i);
        for axis in 0..3 {
            for dir in [0usize, 1] {
                let mut c = [x, y, z];
                let outside = if dir == 0 {
                    if c[axis] == 0 {
                        true
                    } else {
                        c[axis] -= 1;
                        !solid[g.idx(c[0], c[1], c[2])]
                    }
                } else if c[axis] + 1 >= g.d[axis] {
                    true
                } else {
                    c[axis] += 1;
                    !solid[g.idx(c[0], c[1], c[2])]
                };
                if !outside {
                    continue;
                }
                // the face's 4 corners: plane at x[axis] + dir, spanned by the two other axes (u, v) with u x v = +axis
                let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                let mut base = [x, y, z];
                base[axis] += dir;
                let corner = |du: usize, dv: usize| {
                    let mut k = base;
                    k[u] += du;
                    k[v] += dv;
                    k
                };
                let q = [corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)];
                let ids: Vec<u32> = q.iter().map(|&k| vert(k, &mut pos)).collect();
                // u x v = +axis: (0,0) (1,0) (1,1) (0,1) is counter-clockwise seen from +axis
                if dir == 1 {
                    tris.push([ids[0], ids[1], ids[2]]);
                    tris.push([ids[0], ids[2], ids[3]]);
                } else {
                    tris.push([ids[0], ids[2], ids[1]]);
                    tris.push([ids[0], ids[3], ids[2]]);
                }
            }
        }
    }
    TriMesh::new(pos, tris)
}

fn neighbours(m: &TriMesh) -> Vec<Vec<u32>> {
    let mut nb: Vec<Vec<u32>> = vec![Vec::new(); m.n_verts()];
    for (a, b) in m.edges() {
        nb[a as usize].push(b);
        nb[b as usize].push(a);
    }
    nb
}

fn laplace(m: &mut TriMesh, nb: &[Vec<u32>], f: f64) {
    let old = m.positions.clone();
    for v in 0..old.len() {
        if nb[v].is_empty() {
            continue;
        }
        let mut c = [0.0; 3];
        for &u in &nb[v] {
            c = add(c, old[u as usize]);
        }
        let c = scale(c, 1.0 / nb[v].len() as f64);
        m.positions[v] = add(old[v], scale(sub(c, old[v]), f));
    }
}

/// Close the handles of `m` (see the module doc). Returns the closed mesh (or a clone of `m` when the stage does not
/// run) and its statistics.
pub fn close_handles(m: &TriMesh, p: &CloseParams) -> (TriMesh, CloseStats) {
    close_handles_for(m, p, None)
}

/// `close_handles` with the smallest LOD budget for the budget-aware trigger (`tris_per_handle`) and the size rule
/// (`noise_quad_edges`).
pub fn close_handles_for(m: &TriMesh, p: &CloseParams, min_budget: Option<usize>) -> (TriMesh, CloseStats) {
    let t0 = std::time::Instant::now();
    let (chi, comps, bnd) = topology_numbers(m);
    let mut st = CloseStats { chi_in: chi, components_in: comps, boundary_edges_in: bnd, ..Default::default() };
    let excess = (chi - 2 * comps as i64).abs();
    let by_chi = match min_budget {
        Some(b) if p.tris_per_handle > 0.0 => excess > p.chi_trigger && (excess as f64 / 2.0) * p.tris_per_handle > b as f64,
        _ => excess > p.chi_trigger,
    };
    let fire = by_chi || bnd > 0;
    // FYM-Q4 size rule: a closed input the budget trigger leaves alone, with more handles than `chi_trigger` / 2 (the
    // closing re-surfaces the whole mesh: a fixed shape cost that 1 - 3 closed handles did not pay back on the dev set),
    // at a known budget
    let size_budget = match min_budget {
        Some(b) if p.mode == "auto" && !fire && p.noise_quad_edges > 0.0 && excess > p.chi_trigger && b > 0 && m.n_faces() > 0 => Some(b),
        _ => None,
    };
    if p.mode == "off" || (p.mode != "always" && !fire && size_budget.is_none()) || m.n_faces() == 0 {
        st.seconds = t0.elapsed().as_secs_f64();
        return (m.clone(), st);
    }
    let (lo, hi) = m.bbox();
    let diag = dist(lo, hi);
    let ext = sub(hi, lo);
    let mut cell = p.cell_rel * diag;
    let maxe = ext[0].max(ext[1]).max(ext[2]);
    if maxe / cell > p.max_cells_axis as f64 {
        cell = maxe / p.max_cells_axis as f64;
    }
    // a zero-extent / non-finite box or a non-positive / non-finite cell gives no usable grid (cell 0 collapses every
    // sample into one cell and every vertex onto `lo`): the input goes on unchanged
    if !(cell.is_finite() && cell > 0.0) {
        st.seconds = t0.elapsed().as_secs_f64();
        return (m.clone(), st);
    }
    // radii tried: 1 ..= max_close (count triggers), or 1 ..= the largest radius whose closing fills only gaps narrower
    // than `noise_quad_edges` quad edges (size rule; a closing of radius r fills gaps up to ~2 r + 1 cells)
    let r_lo = p.min_close.max(1);
    let mut r_hi = p.max_close.max(r_lo);
    if let Some(b) = size_budget {
        let area = m.area();
        let quad_edge = (2.0 * area / b as f64).sqrt();
        let width = p.noise_quad_edges * quad_edge;
        let r_k = ((width / cell - 1.0) / 2.0).floor().max(0.0) as usize;
        // too fine a level for this grid: the closing would cost more shape than the handles (guard)
        r_hi = if quad_edge < p.noise_min_cell_ratio * cell { 0 } else { r_k.min(p.max_close) };
        st.cell = cell;
        st.size_rule = Some(SizeRuleStats {
            budget: b,
            quad_edge,
            noise_width: width,
            radius_max: r_hi,
            handles_in: (excess / 2) as usize,
            handles_out: (excess / 2) as usize,
            closed: false,
        });
        if r_hi < r_lo {
            st.seconds = t0.elapsed().as_secs_f64();
            return (m.clone(), st);
        }
    }
    // the padding must cover the largest radius tried (r_hi exceeds max_close when min_close > max_close)
    let pad = p.max_close.max(r_hi) + 3;
    let glo = [lo[0] - pad as f64 * cell, lo[1] - pad as f64 * cell, lo[2] - pad as f64 * cell];
    let d = [0, 1, 2].map(|k| (ext[k] / cell).ceil() as usize + 2 * pad + 1);
    let g = Grid { lo: glo, cell, d };
    st.cell = cell;
    st.dims = d;
    // 1. surface cells (dense barycentric sampling, step <= cell / 2)
    let mut surf = vec![false; g.n()];
    for f in 0..m.n_faces() {
        let (a, b, c) = m.tri(f);
        let l = dist(a, b).max(dist(b, c)).max(dist(c, a));
        let k = ((2.0 * l / cell).ceil() as usize).max(1);
        for i in 0..=k {
            for j in 0..=k - i {
                let (u, v) = (i as f64 / k as f64, j as f64 / k as f64);
                let q = add(a, add(scale(sub(b, a), u), scale(sub(c, a), v)));
                let cc = g.cell_of(q);
                surf[g.idx(cc[0], cc[1], cc[2])] = true;
            }
        }
    }
    let target = 2 * comps.max(1) as i64;
    // the size rule stops only when no handle is left (it never closes more than its radius allows)
    let stop_excess = if size_budget.is_some() { 0 } else { p.chi_trigger };
    let mut best: Option<(TriMesh, usize, i64, usize)> = None;
    for r in r_lo..=r_hi {
        // 2. closing: outside = flood through cells farther than r from the surface, then dilated by r
        let mut obst = surf.clone();
        dilate(&g, &mut obst, r);
        let mut out = vec![false; g.n()];
        let mut dq = VecDeque::new();
        for i in 0..g.n() {
            let [x, y, z] = g.coords(i);
            let border = x == 0 || y == 0 || z == 0 || x + 1 == d[0] || y + 1 == d[1] || z + 1 == d[2];
            if border && !obst[i] {
                out[i] = true;
                dq.push_back(i);
            }
        }
        while let Some(i) = dq.pop_front() {
            let [x, y, z] = g.coords(i);
            let mut nbr = Vec::with_capacity(6);
            if x > 0 {
                nbr.push(i - 1);
            }
            if x + 1 < d[0] {
                nbr.push(i + 1);
            }
            if y > 0 {
                nbr.push(i - d[0]);
            }
            if y + 1 < d[1] {
                nbr.push(i + d[0]);
            }
            if z > 0 {
                nbr.push(i - d[0] * d[1]);
            }
            if z + 1 < d[2] {
                nbr.push(i + d[0] * d[1]);
            }
            for j in nbr {
                if !out[j] && !obst[j] {
                    out[j] = true;
                    dq.push_back(j);
                }
            }
        }
        dilate(&g, &mut out, r);
        let mut solid: Vec<bool> = out.iter().map(|&o| !o).collect();
        let fills = well_compose(&g, &mut solid);
        let bm = boundary_mesh(&g, &solid);
        let (c2, k2, _) = topology_numbers(&bm);
        st.tries.push((r, c2));
        let excess = (c2 - 2 * k2 as i64).abs();
        let better = match &best {
            None => true,
            Some((_, _, bc, bk)) => excess < (bc - 2 * *bk as i64).abs(),
        };
        if better {
            best = Some((bm, r, c2, k2));
            st.well_composed_fills = fills;
        }
        if excess <= stop_excess || c2 >= target {
            break;
        }
    }
    let (mut cm, r, best_chi, best_k) = best.unwrap();
    if let Some(sr) = st.size_rule.as_mut() {
        // accept the closing only when it removed handles (the larger ones are kept by construction: radius)
        let left = ((best_chi - 2 * best_k as i64).abs() / 2) as usize;
        if left >= sr.handles_in {
            st.seconds = t0.elapsed().as_secs_f64();
            return (m.clone(), st);
        }
        sr.handles_out = left;
        sr.closed = true;
    }
    st.triggered = true;
    st.radius = r;
    // 4. Taubin smoothing (lambda / mu) + projection onto the HIGH where it is there
    let nb = neighbours(&cm);
    let bvh = Bvh::from_mesh(m);
    let mut projected = 0usize;
    for round in 0..p.project_rounds.max(1) {
        for _ in 0..p.taubin_iters {
            laplace(&mut cm, &nb, 0.5);
            laplace(&mut cm, &nb, -0.53);
        }
        let vn = cm.vertex_normals();
        projected = 0;
        for v in 0..cm.n_verts() {
            if nb[v].is_empty() {
                continue;
            }
            if let Some(h) = bvh.closest(cm.positions[v]) {
                if h.dist2.sqrt() <= p.project_cells * cell && dot(m.face_normal(h.prim as usize), vn[v]) >= p.project_normal_min {
                    cm.positions[v] = h.point;
                    projected += 1;
                }
            }
        }
        let _ = round;
    }
    st.projected_share = projected as f64 / cm.n_verts().max(1) as f64;
    // FYM-Q8 skin guard: a closing that wrapped an open sheet (about twice its area) is dropped
    let area_in = m.area();
    if p.skin_max_area_ratio > 0.0 && area_in > 0.0 {
        let ratio = cm.area() / area_in;
        if ratio > p.skin_max_area_ratio {
            st.triggered = false;
            st.skin_area_ratio = Some(ratio);
            st.seconds = t0.elapsed().as_secs_f64();
            return (m.clone(), st);
        }
    }
    let (c3, k3, b3) = topology_numbers(&cm);
    st.chi_out = c3;
    st.components_out = k3;
    st.boundary_edges_out = b3;
    st.faces_out = cm.n_faces();
    st.seconds = t0.elapsed().as_secs_f64();
    (cm, st)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A box with `n` square through-holes (a slatted panel): genus n. Built as a voxel solid's boundary.
    fn holed_slab(n: usize) -> TriMesh {
        // 1 m x 0.2 m x 1 m slab, holes 0.02 m wide through y
        let cell = 0.01;
        let d = [100 + 8, 20 + 8, 100 + 8];
        let g = Grid { lo: [-0.04, -0.04, -0.04], cell, d };
        let mut solid = vec![false; g.n()];
        for z in 4..104 {
            for y in 4..24 {
                for x in 4..104 {
                    let hole = (0..n).any(|k| {
                        let x0 = 14 + 10 * k;
                        x >= x0 && x < x0 + 2 && (40..60).contains(&z)
                    });
                    if !hole {
                        solid[g.idx(x, y, z)] = true;
                    }
                }
            }
        }
        boundary_mesh(&g, &solid)
    }

    #[test]
    fn polish10_point_sized_input_goes_on_unchanged() {
        let m = TriMesh::new(vec![[1.0, 2.0, 3.0]; 3], vec![[0, 1, 2]]);
        let p = CloseParams { mode: "always".into(), ..Default::default() };
        let (out, st) = close_handles(&m, &p);
        assert_eq!(out.positions, m.positions);
        assert_eq!(out.triangles, m.triangles);
        assert!(st.cell == 0.0 && st.dims == [0, 0, 0], "{st:?}");
    }

    #[test]
    fn voxel_boundary_is_a_closed_manifold_with_the_right_genus() {
        let m = holed_slab(5);
        let (chi, comps, bnd) = topology_numbers(&m);
        assert_eq!((comps, bnd), (1, 0));
        assert_eq!(chi, 2 - 2 * 5, "genus 5 slab");
        let c = crate::halfedge::topology_report(&m);
        assert_eq!(c.nonmanifold_edges, 0, "{c:?}");
    }

    #[test]
    fn closing_removes_narrow_handles_and_keeps_the_shape() {
        let m = holed_slab(5);
        let p = CloseParams { cell_rel: 0.01 / 1.43, ..Default::default() };
        let (cm, st) = close_handles(&m, &p);
        assert!(st.triggered);
        assert_eq!(st.chi_out, 2, "{st:?}");
        assert_eq!(st.boundary_edges_out, 0);
        // the closed slab keeps its outer size
        let ((lo, hi), (lo2, hi2)) = (m.bbox(), cm.bbox());
        for k in 0..3 {
            assert!((lo[k] - lo2[k]).abs() < 0.02 && (hi[k] - hi2[k]).abs() < 0.02, "{lo:?} {hi:?} vs {lo2:?} {hi2:?}");
        }
        assert!(st.projected_share > 0.5, "{st:?}");
    }

    #[test]
    fn closing_does_not_run_on_a_sphere_like_input() {
        let m = holed_slab(0);
        let (cm, st) = close_handles(&m, &CloseParams::default());
        assert!(!st.triggered);
        assert_eq!(cm.n_faces(), m.n_faces());
    }

    /// FYM-Q4: the same 1 m x 0.2 m x 1 m slab with through-holes of the given (x start cell, width cells); 1 cell =
    /// 0.01 m, every hole spans z 0.36 .. 0.56 m.
    fn slab_with(holes: &[(usize, usize)]) -> TriMesh {
        let cell = 0.01;
        let d = [100 + 8, 20 + 8, 100 + 8];
        let g = Grid { lo: [-0.04, -0.04, -0.04], cell, d };
        let mut solid = vec![false; g.n()];
        for z in 4..104 {
            for y in 4..24 {
                for x in 4..104 {
                    let hole = holes.iter().any(|&(x0, w)| x >= x0 && x < x0 + w && (40..60).contains(&z));
                    if !hole {
                        solid[g.idx(x, y, z)] = true;
                    }
                }
            }
        }
        boundary_mesh(&g, &solid)
    }

    fn torus(big: f64, small: f64, nu: usize, nv: usize) -> TriMesh {
        let mut pos = Vec::new();
        for i in 0..nu {
            for j in 0..nv {
                let (u, v) = (i as f64 * std::f64::consts::TAU / nu as f64, j as f64 * std::f64::consts::TAU / nv as f64);
                pos.push([(big + small * v.cos()) * u.cos(), (big + small * v.cos()) * u.sin(), small * v.sin()]);
            }
        }
        let id = |i: usize, j: usize| ((i % nu) * nv + j % nv) as u32;
        let mut tris = Vec::new();
        for i in 0..nu {
            for j in 0..nv {
                tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
                tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
        TriMesh::new(pos, tris)
    }

    fn size_rule(k: f64) -> CloseParams {
        CloseParams { noise_quad_edges: k, ..Default::default() }
    }

    const NARROW: [(usize, usize); 5] = [(14, 2), (24, 2), (34, 2), (44, 2), (54, 2)];

    #[test]
    fn q4_size_rule_closes_sub_quad_tunnels_on_a_closed_plate() {
        let m = slab_with(&NARROW);
        assert_eq!(topology_numbers(&m), (2 - 2 * 5, 1, 0));
        // 5 handles x 40 triangles = 200 < 2,000: the count trigger stays off; the slots (2 cm) are under one quad edge
        let (plain, st0) = close_handles_for(&m, &CloseParams::default(), Some(2000));
        assert!(!st0.triggered && st0.size_rule.is_none() && plain.n_faces() == m.n_faces(), "{st0:?}");
        let (cm, st) = close_handles_for(&m, &size_rule(2.0), Some(2000));
        assert!(st.triggered, "{st:?}");
        let sr = st.size_rule.clone().unwrap();
        assert!(sr.closed && sr.handles_in == 5 && sr.handles_out == 0, "{sr:?}");
        assert_eq!((st.chi_out, st.components_out, st.boundary_edges_out), (2, 1, 0), "watertight in -> watertight out: {st:?}");
        assert_eq!(crate::halfedge::topology_report(&cm).nonmanifold_edges, 0);
    }

    #[test]
    fn q4_size_rule_keeps_a_torus_and_a_wide_hole() {
        // a torus (1 handle: under the chi_trigger floor, never probed) and 5 wide holes (probed: all kept by size)
        let (cm, st) = close_handles_for(&torus(1.0, 0.4, 96, 48), &size_rule(2.0), Some(2000));
        assert!(!st.triggered && st.size_rule.is_none() && cm.n_faces() == 96 * 48 * 2, "{st:?}");
        let wide = [(8, 15), (26, 15), (44, 15), (62, 15), (80, 15)];
        for (name, m) in [("wide holes", slab_with(&wide))] {
            for b in [500, 2000, 5000, 50000] {
                let (cm, st) = close_handles_for(&m, &size_rule(2.0), Some(b));
                assert!(!st.triggered, "{name} at {b}: a real handle must be kept: {st:?}");
                let sr = st.size_rule.clone().unwrap();
                assert!(!sr.closed && sr.handles_in == 5 && sr.handles_out == 5, "{name} at {b}: {sr:?}");
                assert_eq!((cm.positions.clone(), cm.triangles.clone()), (m.positions.clone(), m.triangles.clone()), "{name}: input unchanged");
            }
        }
    }

    #[test]
    fn q4_size_rule_closes_the_small_and_keeps_the_large() {
        let m = slab_with(&[(10, 2), (16, 2), (22, 2), (28, 2), (40, 20), (70, 25)]);
        assert_eq!(topology_numbers(&m).0, 2 - 2 * 6);
        let (cm, st) = close_handles_for(&m, &size_rule(2.0), Some(2000));
        assert!(st.triggered, "{st:?}");
        let sr = st.size_rule.clone().unwrap();
        assert_eq!((sr.handles_in, sr.handles_out, sr.closed), (6, 2, true), "{sr:?}");
        assert_eq!((st.chi_out, st.boundary_edges_out), (2 - 2 * 2, 0), "two large handles kept, closed surface: {st:?}");
        let _ = cm;
    }

    #[test]
    fn q4_size_rule_depends_on_the_level() {
        // 2 cm slots: below the quad edge at 2,000 triangles (~5 cm), above it at 50,000 (~1 cm)
        let m = slab_with(&NARROW);
        let (_, lo) = close_handles_for(&m, &size_rule(2.0), Some(2000));
        let (hm, hi) = close_handles_for(&m, &size_rule(2.0), Some(50000));
        assert!(lo.triggered && lo.size_rule.as_ref().unwrap().closed && lo.chi_out == 2, "closed at 2,000: {lo:?}");
        // the same slots with 2 handles only: under the chi_trigger floor, not probed
        let (_, few) = close_handles_for(&slab_with(&NARROW[..2]), &size_rule(2.0), Some(2000));
        assert!(!few.triggered && few.size_rule.is_none(), "{few:?}");
        assert!(!hi.triggered && !hi.size_rule.as_ref().unwrap().closed, "kept at 50,000: {hi:?}");
        assert_eq!(hi.size_rule.as_ref().unwrap().radius_max, 0, "{hi:?}");
        assert_eq!(hm.n_faces(), m.n_faces());
        assert!(lo.size_rule.as_ref().unwrap().quad_edge > 4.0 * hi.size_rule.as_ref().unwrap().quad_edge);
    }

    #[test]
    fn q4_size_rule_guard_skips_levels_finer_than_the_grid() {
        // 2 cm slots, k = 8: wide enough at 30,000 triangles (quad edge ~1.5 cm = 1.7 cells), but the quad edge is
        // under 2 closing cells: the guard keeps the input; with the guard at 1 the same call closes
        let m = slab_with(&NARROW);
        let (cm, st) = close_handles_for(&m, &size_rule(8.0), Some(30000));
        let sr = st.size_rule.clone().unwrap();
        assert!(sr.quad_edge < 2.0 * st.cell && !st.triggered && sr.radius_max == 0, "{st:?}");
        assert_eq!(cm.n_faces(), m.n_faces());
        let (_, st1) = close_handles_for(&m, &CloseParams { noise_min_cell_ratio: 1.0, ..size_rule(8.0) }, Some(30000));
        assert!(st1.triggered && st1.size_rule.as_ref().unwrap().closed, "{st1:?}");
    }

    #[test]
    fn p18_zero_extent_input_is_returned_unchanged() {
        let m = TriMesh::new(vec![[1.0, 1.0, 1.0]; 3], vec![[0, 1, 2]]);
        let p = CloseParams { mode: "always".into(), ..Default::default() };
        let (cm, st) = close_handles(&m, &p);
        assert!(!st.triggered, "{st:?}");
        assert_eq!((cm.positions.clone(), cm.triangles.clone()), (m.positions.clone(), m.triangles.clone()));
    }

    #[test]
    fn p18_padding_covers_min_close_above_max_close() {
        let m = holed_slab(0);
        let base = CloseParams { mode: "always".into(), cell_rel: 0.02, ..Default::default() };
        let (_, a) = close_handles(&m, &CloseParams { min_close: 5, max_close: 1, ..base.clone() });
        let (_, b) = close_handles(&m, &CloseParams { min_close: 5, max_close: 5, ..base });
        assert_eq!(a.dims, b.dims, "grid padding must cover radius 5: {a:?} vs {b:?}");
    }

    #[test]
    fn q4_new_keys_stay_out_of_the_default_json() {
        let j = serde_json::to_string(&CloseParams::default()).unwrap();
        assert!(!j.contains("noise_"), "{j}");
        let j = serde_json::to_string(&size_rule(2.0)).unwrap();
        assert!(j.contains("\"noise_quad_edges\":2.0") && !j.contains("noise_min_cell_ratio"), "{j}");
        let back: CloseParams = serde_json::from_str(r#"{"noise_quad_edges": 2}"#).unwrap();
        assert_eq!((back.noise_quad_edges, back.noise_min_cell_ratio), (2.0, 2.0));
    }

    #[test]
    fn q4_size_rule_needs_a_budget_and_a_positive_k_and_is_deterministic() {
        let m = slab_with(&NARROW);
        let (_, st) = close_handles(&m, &size_rule(2.0));
        // without a budget the plain chi trigger decides (5 handles > 3: it fires); the size rule is not evaluated
        assert!(st.triggered && st.size_rule.is_none(), "no budget, no size rule: {st:?}");
        let (_, st) = close_handles_for(&m, &size_rule(0.0), Some(2000));
        assert!(!st.triggered && st.size_rule.is_none(), "k = 0 is off: {st:?}");
        let (_, st) = close_handles_for(&m, &CloseParams { mode: "off".into(), ..size_rule(2.0) }, Some(2000));
        assert!(!st.triggered, "mode off wins: {st:?}");
        let (a, _) = close_handles_for(&m, &size_rule(2.0), Some(2000));
        let (b, _) = close_handles_for(&m, &size_rule(2.0), Some(2000));
        assert_eq!(a.triangles, b.triangles);
        assert!(a.positions.iter().zip(&b.positions).all(|(p, q)| p.iter().zip(q).all(|(x, y)| x.to_bits() == y.to_bits())));
    }
}
