//! L4a voxel SDF: the grid, the inside/outside sign on a sparse brick grid, the exterior flood (hidden cavities
//! vanish) and the narrow-band unsigned distance (see the module docs of [`crate::voxel`] for the method).
//!
//! Storage (sparse): the grid is cut into 8 x 8 x 8-node bricks. A brick that no input triangle touches has one
//! uniform sign (4 bytes in the brick table, no per-node data); an *active* brick (a triangle meets its node box)
//! stores one inside bit per node (64 bytes per 512 nodes) plus, during the flood, one exterior bit per node. The
//! signed crossings of the axis lines are kept per line (8 bytes per crossing + 4 bytes per line and axis). The
//! distance is stored only on the corner nodes of the cells the surface passes (12 bytes per node).

use crate::math::*;
use rayon::prelude::*;
use std::collections::VecDeque;

/// Fraction of a cell the node lattice is shifted by (1 - 1/golden ratio): far from simple fractions.
pub const GRID_SHIFT: f64 = 0.381_966_011_250_105;
/// Brick edge length in nodes.
pub const BRICK: usize = 8;
const BRICK_NODES: usize = BRICK * BRICK * BRICK;
/// Brick-table entries of bricks without per-node data.
pub(crate) const UNIFORM_OUT: u32 = u32::MAX;
pub(crate) const UNIFORM_IN: u32 = u32::MAX - 1;

/// The node lattice: node (i, j, k) sits at `lo + (i, j, k) * cell`; `n` nodes per axis, a multiple of [`BRICK`].
#[derive(Clone, Debug)]
pub struct Grid {
    pub lo: V3,
    pub cell: f64,
    pub n: [usize; 3],
    pub nb: [usize; 3],
}

impl Grid {
    /// The grid covering `[bmin, bmax]` with at least `pad` empty node layers on every side (the high side gets up
    /// to `BRICK - 1` more, to fill the last brick). The first node sits `pad + GRID_SHIFT` cells below `bmin`, so
    /// the planes and symmetry axes of "nice" input (a box at round coordinates, a mesh symmetric about its box
    /// centre) do not fall exactly on node planes, where a node's sign would be decided by a tie-break that any
    /// rounding (an offset, a scale) can flip.
    pub fn new(bmin: V3, bmax: V3, cell: f64, pad: usize) -> Grid {
        let n0 = Self::nodes_for(bmin, bmax, cell, pad);
        let mut n = [0usize; 3];
        let mut nb = [0usize; 3];
        for k in 0..3 {
            nb[k] = (n0[k] as usize).div_ceil(BRICK);
            n[k] = nb[k] * BRICK;
        }
        let p = (pad as f64 + GRID_SHIFT) * cell;
        Grid { lo: [bmin[0] - p, bmin[1] - p, bmin[2] - p], cell, n, nb }
    }
    /// Nodes per axis a grid for this box and cell needs (before rounding up to whole bricks).
    pub fn nodes_for(bmin: V3, bmax: V3, cell: f64, pad: usize) -> [f64; 3] {
        let mut n = [0.0; 3];
        for k in 0..3 {
            n[k] = ((bmax[k] - bmin[k]) / cell + 2.0 * pad as f64 + GRID_SHIFT).ceil().max(0.0) + 1.0;
        }
        n
    }
    #[inline]
    pub fn to_grid(&self, p: V3) -> V3 {
        [(p[0] - self.lo[0]) / self.cell, (p[1] - self.lo[1]) / self.cell, (p[2] - self.lo[2]) / self.cell]
    }
    #[inline]
    pub fn to_world(&self, g: V3) -> V3 {
        [self.lo[0] + g[0] * self.cell, self.lo[1] + g[1] * self.cell, self.lo[2] + g[2] * self.cell]
    }
    #[inline]
    pub fn node_id(&self, i: usize, j: usize, k: usize) -> u64 {
        (i + self.n[0] * (j + self.n[1] * k)) as u64
    }
    #[inline]
    pub fn node_ijk(&self, id: u64) -> [usize; 3] {
        let id = id as usize;
        [id % self.n[0], (id / self.n[0]) % self.n[1], id / (self.n[0] * self.n[1])]
    }
    #[inline]
    pub fn brick_index(&self, b: [usize; 3]) -> usize {
        b[0] + self.nb[0] * (b[1] + self.nb[1] * b[2])
    }
    #[inline]
    pub fn brick_ijk(&self, b: usize) -> [usize; 3] {
        [b % self.nb[0], (b / self.nb[0]) % self.nb[1], b / (self.nb[0] * self.nb[1])]
    }
    pub fn bricks(&self) -> usize {
        self.nb[0] * self.nb[1] * self.nb[2]
    }
    pub fn nodes(&self) -> u64 {
        (self.n[0] * self.n[1] * self.n[2]) as u64
    }
}

#[inline]
fn local(l: [usize; 3]) -> usize {
    l[0] + BRICK * (l[1] + BRICK * l[2])
}

// ------------------------------------------------------------------------------------------- axis-line crossings

/// Signed crossings of the node lines parallel to one axis (`axis`), CSR over the lines (u + nu * v with
/// u = (axis + 1) % 3, v = (axis + 2) % 3). Per crossing: the first node index after it along the axis and the
/// winding number after it (cumulative, entering = +1).
pub struct Columns {
    pub axis: usize,
    nu: usize,
    off: Vec<u32>,
    kf: Vec<u32>,
    cum: Vec<i32>,
    pub leaky: usize,
}

impl Columns {
    #[inline]
    fn range(&self, u: usize, v: usize) -> (usize, usize) {
        let c = u + self.nu * v;
        (self.off[c] as usize, self.off[c + 1] as usize)
    }
    pub fn crossings(&self) -> usize {
        self.kf.len()
    }
    pub fn heap_bytes(&self) -> usize {
        self.off.capacity() * 4 + self.kf.capacity() * 4 + self.cum.capacity() * 4
    }
    /// The line's vote at node index `t` along the axis: Some(winding != 0), None when the line is leaky (its
    /// crossings do not sum to zero: it passes a hole, a fold or a lone sheet, so neither end is trustworthy).
    #[inline]
    fn vote(&self, u: usize, v: usize, t: usize) -> Option<bool> {
        if self.off[u + self.nu * v] == self.off[u + self.nu * v + 1] {
            return Some(false);
        }
        let (s, e) = self.range(u, v);
        if e > s && self.cum[e - 1] != 0 {
            return None;
        }
        let i = self.kf[s..e].partition_point(|&k| k as usize <= t);
        Some(i > 0 && self.cum[s + i - 1] != 0)
    }
    /// Does a triangle cross the segment from node `t` to node `t + 1` of line (u, v)?
    #[inline]
    fn crossed(&self, u: usize, v: usize, t: usize) -> bool {
        let (s, e) = self.range(u, v);
        let i = s + self.kf[s..e].partition_point(|&k| k as usize <= t);
        i < e && self.kf[i] as usize == t + 1
    }
}

/// Edge function of the directed projected edge X -> Y at the point P = (pu, pv), with a symbolic tie-break:
/// P is perturbed by (eps, eps^2), so a point exactly on an edge or a vertex belongs to exactly one side. The
/// value is computed as fl(fl(Xu-Pu) fl(Yv-Pv)) - fl(fl(Xv-Pv) fl(Yu-Pu)): swapping X and Y swaps the two
/// products, so the two triangles sharing an edge see exactly opposite values (watertight on shared edges).
#[inline]
fn edge_fn(xu: f64, xv: f64, yu: f64, yv: f64, pu: f64, pv: f64) -> (f64, i8) {
    let val = (xu - pu) * (yv - pv) - (xv - pv) * (yu - pu);
    let s = if val > 0.0 {
        1
    } else if val < 0.0 {
        -1
    } else {
        let d = xv - yv;
        if d > 0.0 {
            1
        } else if d < 0.0 {
            -1
        } else {
            let d2 = yu - xu;
            if d2 > 0.0 {
                1
            } else if d2 < 0.0 {
                -1
            } else {
                0
            }
        }
    };
    (val, s)
}

/// Append the crossings of triangle `t` (grid space) with the node lines along `a` as packed keys
/// `line << 33 | first_node_after << 1 | (entering)`.
fn tri_crossings(t: [V3; 3], a: usize, nu: usize, nv: usize, na: usize, out: &mut Vec<u64>) {
    let (u, v) = ((a + 1) % 3, (a + 2) % 3);
    let [pa, pb, pc] = t;
    // the normal's axis component = the projected doubled area (u, v, a cyclic)
    let area = (pb[u] - pa[u]) * (pc[v] - pa[v]) - (pb[v] - pa[v]) * (pc[u] - pa[u]);
    if area.is_nan() || area == 0.0 {
        return; // the line direction lies in the triangle's plane (or the triangle is degenerate): no crossing
    }
    let s: i8 = if area > 0.0 { 1 } else { -1 };
    let entering = area < 0.0; // n . axis < 0: moving +axis enters the solid
    let umin = pa[u].min(pb[u]).min(pc[u]);
    let umax = pa[u].max(pb[u]).max(pc[u]);
    let u0 = umin.floor().max(0.0) as usize;
    let u1 = (umax.ceil().max(0.0) as usize).min(nu - 1);
    if umin > (nu - 1) as f64 + 1.0 || umax < -1.0 {
        return;
    }
    let edges = [(pa, pb), (pb, pc), (pc, pa)];
    for uu in u0..=u1 {
        let pu = uu as f64;
        let (mut vlo, mut vhi) = (f64::INFINITY, f64::NEG_INFINITY);
        for (x, y) in edges {
            let (dx, dy) = (x[u] - pu, y[u] - pu);
            if dx * dy <= 0.0 {
                if x[u] == y[u] {
                    vlo = vlo.min(x[v].min(y[v]));
                    vhi = vhi.max(x[v].max(y[v]));
                } else {
                    let w = (pu - x[u]) / (y[u] - x[u]);
                    let vv = x[v] + w * (y[v] - x[v]);
                    vlo = vlo.min(vv);
                    vhi = vhi.max(vv);
                }
            }
        }
        // the row can still hold a perturbed hit when the triangle only touches it at a vertex: widen by one
        if vlo > vhi {
            continue;
        }
        let v0 = (vlo.floor() - 1.0).max(0.0) as usize;
        let v1f = (vhi.ceil() + 1.0).min((nv - 1) as f64);
        if v1f < 0.0 {
            continue;
        }
        let v1 = v1f as usize;
        for vv in v0..=v1 {
            let pv = vv as f64;
            let (wa, sa) = edge_fn(pb[u], pb[v], pc[u], pc[v], pu, pv);
            if sa != s {
                continue;
            }
            let (wb, sb) = edge_fn(pc[u], pc[v], pa[u], pa[v], pu, pv);
            if sb != s {
                continue;
            }
            let (wc, sc) = edge_fn(pa[u], pa[v], pb[u], pb[v], pu, pv);
            if sc != s {
                continue;
            }
            let den = wa + wb + wc;
            let t = if den != 0.0 { (wa * pa[a] + wb * pb[a] + wc * pc[a]) / den } else { (pa[a] + pb[a] + pc[a]) / 3.0 };
            let kf = if t.is_nan() { 0.0 } else { (t.floor() + 1.0).clamp(0.0, na as f64) };
            let line = (uu + nu * vv) as u64;
            out.push(line << 33 | (kf as u64) << 1 | entering as u64);
        }
    }
}

/// The signed crossings of every node line along `a`.
pub fn build_columns(g: &Grid, gpos: &[V3], tris: &[[u32; 3]], a: usize) -> Columns {
    let (u, v) = ((a + 1) % 3, (a + 2) % 3);
    let (nu, nv, na) = (g.n[u], g.n[v], g.n[a]);
    let mut keys: Vec<u64> = tris
        .par_chunks(2048)
        // FYM-T43: unindexed collect: rayon documents no order here (its implementation keeps the source order);
        // pinned by tests/t43_voxel_determinism.rs (1 vs 8 threads, byte-equal). Do not rely on it for new sites.
        .flat_map_iter(|ch| {
            let mut out = Vec::new();
            for t in ch {
                tri_crossings([gpos[t[0] as usize], gpos[t[1] as usize], gpos[t[2] as usize]], a, nu, nv, na, &mut out);
            }
            out
        })
        .collect();
    keys.par_sort_unstable();
    let nl = nu * nv;
    let mut off = vec![0u32; nl + 1];
    for &k in &keys {
        off[(k >> 33) as usize + 1] += 1;
    }
    for i in 0..nl {
        off[i + 1] += off[i];
    }
    let mut kf = Vec::with_capacity(keys.len());
    let mut cum = Vec::with_capacity(keys.len());
    let mut leaky = 0;
    for l in 0..nl {
        let mut w = 0i32;
        for &k in &keys[off[l] as usize..off[l + 1] as usize] {
            w += if k & 1 == 1 { 1 } else { -1 };
            kf.push(((k >> 1) & 0xFFFF_FFFF) as u32);
            cum.push(w);
        }
        if w != 0 {
            leaky += 1;
        }
    }
    Columns { axis: a, nu, off, kf, cum, leaky }
}

// ------------------------------------------------------------------------------------------------- active bricks

/// Separating-axis test of a triangle against an axis-aligned box (centre `c`, half extents `h`), closed.
fn tri_box(c: V3, h: V3, t: [V3; 3]) -> bool {
    let v = [sub(t[0], c), sub(t[1], c), sub(t[2], c)];
    for k in 0..3 {
        let mn = v[0][k].min(v[1][k]).min(v[2][k]);
        let mx = v[0][k].max(v[1][k]).max(v[2][k]);
        if mn > h[k] || mx < -h[k] {
            return false;
        }
    }
    let e = [sub(v[1], v[0]), sub(v[2], v[1]), sub(v[0], v[2])];
    let n = cross(e[0], e[1]);
    let r = h[0] * n[0].abs() + h[1] * n[1].abs() + h[2] * n[2].abs();
    if dot(n, v[0]).abs() > r {
        return false;
    }
    for ed in e {
        for k in 0..3 {
            let mut ax = [0.0; 3];
            // unit_k x ed
            let (k1, k2) = ((k + 1) % 3, (k + 2) % 3);
            ax[k1] = -ed[k2];
            ax[k2] = ed[k1];
            let p = [dot(ax, v[0]), dot(ax, v[1]), dot(ax, v[2])];
            let r = h[0] * ax[0].abs() + h[1] * ax[1].abs() + h[2] * ax[2].abs();
            if p[0].min(p[1]).min(p[2]) > r || p[0].max(p[1]).max(p[2]) < -r {
                return false;
            }
        }
    }
    true
}

/// Sorted ids of the bricks whose closed node box a triangle meets (only there can two nodes of one brick differ).
pub fn active_bricks(g: &Grid, gpos: &[V3], tris: &[[u32; 3]]) -> Vec<u32> {
    const EPS: f64 = 1e-6;
    let bs = BRICK as f64;
    let mut ids: Vec<u32> = tris
        .par_chunks(2048)
        // FYM-T43: unindexed collect: rayon documents no order here (its implementation keeps the source order);
        // pinned by tests/t43_voxel_determinism.rs (1 vs 8 threads, byte-equal). Do not rely on it for new sites.
        .flat_map_iter(|ch| {
            let mut out = Vec::new();
            for t in ch {
                let p = [gpos[t[0] as usize], gpos[t[1] as usize], gpos[t[2] as usize]];
                let mut r = [(0usize, 0usize); 3];
                let mut empty = false;
                for k in 0..3 {
                    let mn = p[0][k].min(p[1][k]).min(p[2][k]) - EPS;
                    let mx = p[0][k].max(p[1][k]).max(p[2][k]) + EPS;
                    let b0 = ((mn - (bs - 1.0)) / bs).ceil().max(0.0);
                    let b1 = (mx / bs).floor().min((g.nb[k] - 1) as f64);
                    if b1 < b0 {
                        empty = true;
                        break;
                    }
                    r[k] = (b0 as usize, b1 as usize);
                }
                if empty {
                    continue;
                }
                let single = r.iter().all(|x| x.0 == x.1);
                for bz in r[2].0..=r[2].1 {
                    for by in r[1].0..=r[1].1 {
                        for bx in r[0].0..=r[0].1 {
                            let b = [bx, by, bz];
                            if !single {
                                let c = [0, 1, 2].map(|k| (b[k] * BRICK) as f64 + 0.5 * (bs - 1.0));
                                let h = [0.5 * (bs - 1.0) + EPS; 3];
                                if !tri_box(c, h, p) {
                                    continue;
                                }
                            }
                            out.push(g.brick_index(b) as u32);
                        }
                    }
                }
            }
            out
        })
        .collect();
    ids.par_sort_unstable();
    ids.dedup();
    ids
}

// ----------------------------------------------------------------------------------------------------- the sign

/// How the inside/outside sign is decided (see [`crate::voxel`] docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SignMethod {
    /// Signed winding number along the x, y and z node lines, leaky lines abstain, majority of the rest
    /// (ties and all-abstain: outside). Default.
    #[default]
    AxisVote,
    /// Signed winding number along z only (the structure spike's rule); a leaky z line is outside.
    ZWinding,
}

/// The inside/outside field on the sparse brick grid.
#[derive(Clone)]
pub struct SignGrid {
    pub g: Grid,
    /// per brick: slot into `bits`, or UNIFORM_IN / UNIFORM_OUT
    pub table: Vec<u32>,
    pub bits: Vec<[u64; 8]>,
}

impl SignGrid {
    #[inline]
    pub fn inside(&self, i: usize, j: usize, k: usize) -> bool {
        let b = self.g.brick_index([i / BRICK, j / BRICK, k / BRICK]);
        match self.table[b] {
            UNIFORM_IN => true,
            UNIFORM_OUT => false,
            s => {
                let l = local([i % BRICK, j % BRICK, k % BRICK]);
                self.bits[s as usize][l >> 6] >> (l & 63) & 1 == 1
            }
        }
    }
    /// Make node (i, j, k) inside (activates its brick when uniform). Returns true when it changed.
    pub fn set_inside(&mut self, i: usize, j: usize, k: usize) -> bool {
        let b = self.g.brick_index([i / BRICK, j / BRICK, k / BRICK]);
        let s = match self.table[b] {
            UNIFORM_IN => return false,
            UNIFORM_OUT => {
                self.bits.push([0; 8]);
                let s = (self.bits.len() - 1) as u32;
                self.table[b] = s;
                s
            }
            s => s,
        };
        let l = local([i % BRICK, j % BRICK, k % BRICK]);
        let w = &mut self.bits[s as usize][l >> 6];
        let was = *w >> (l & 63) & 1 == 1;
        *w |= 1 << (l & 63);
        !was
    }
    pub fn active(&self) -> usize {
        self.bits.len()
    }
    pub fn heap_bytes(&self) -> usize {
        self.table.capacity() * 4 + self.bits.capacity() * 64
    }
}

/// Per-node votes of one brick.
fn eval_brick(g: &Grid, cols: &[Columns; 3], method: SignMethod, b: usize) -> [u64; 8] {
    let bo = g.brick_ijk(b).map(|x| x * BRICK);
    let mut vin = [0u8; BRICK_NODES];
    let mut vout = [0u8; BRICK_NODES];
    for c in cols.iter() {
        if method == SignMethod::ZWinding && c.axis != 2 {
            continue;
        }
        let a = c.axis;
        let (u, v) = ((a + 1) % 3, (a + 2) % 3);
        for lv in 0..BRICK {
            for lu in 0..BRICK {
                let (s, e) = c.range(bo[u] + lu, bo[v] + lv);
                if e > s && c.cum[e - 1] != 0 {
                    continue; // leaky line: abstain
                }
                let t0 = bo[a];
                let mut i = s + c.kf[s..e].partition_point(|&k| (k as usize) <= t0);
                let mut w = if i > s { c.cum[i - 1] } else { 0 };
                for la in 0..BRICK {
                    let t = t0 + la;
                    while i < e && (c.kf[i] as usize) <= t {
                        w = c.cum[i];
                        i += 1;
                    }
                    let mut l3 = [0usize; 3];
                    l3[a] = la;
                    l3[u] = lu;
                    l3[v] = lv;
                    let l = local(l3);
                    if w != 0 {
                        vin[l] += 1;
                    } else {
                        vout[l] += 1;
                    }
                }
            }
        }
    }
    let mut out = [0u64; 8];
    for l in 0..BRICK_NODES {
        if vin[l] > vout[l] {
            out[l >> 6] |= 1 << (l & 63);
        }
    }
    out
}

/// 0 = uniformly outside, 1 = uniformly inside, 2 = needs per-node data. A brick no triangle touches has no
/// crossing between its nodes, so every line's vote is constant inside it; it is uniform when, per axis, all 64
/// lines through it vote the same (they can differ without a triangle nearby where a hole is closed: the vote
/// changes across the virtual cap).
fn brick_kind(g: &Grid, cols: &[Columns; 3], method: SignMethod, b: usize) -> u8 {
    let bo = g.brick_ijk(b).map(|x| x * BRICK);
    let (mut vin, mut vout) = (0, 0);
    for c in cols.iter() {
        if method == SignMethod::ZWinding && c.axis != 2 {
            continue;
        }
        let a = c.axis;
        let (u, v) = ((a + 1) % 3, (a + 2) % 3);
        let mut first: Option<Option<bool>> = None;
        for lv in 0..BRICK {
            for lu in 0..BRICK {
                let vt = c.vote(bo[u] + lu, bo[v] + lv, bo[a]);
                match first {
                    None => first = Some(vt),
                    Some(f) if f != vt => return 2,
                    _ => {}
                }
            }
        }
        match first.flatten() {
            Some(true) => vin += 1,
            Some(false) => vout += 1,
            None => {}
        }
    }
    (vin > vout) as u8
}

/// The sign of every node: per-node votes in the bricks a triangle touches or whose lines disagree, one value per
/// uniform brick.
pub fn sign_field(g: &Grid, cols: &[Columns; 3], active: &[u32], method: SignMethod) -> SignGrid {
    let nbt = g.bricks();
    let kind: Vec<u8> = (0..nbt)
        .into_par_iter()
        .map(|b| if active.binary_search(&(b as u32)).is_ok() { 2 } else { brick_kind(g, cols, method, b) })
        .collect();
    let per_node: Vec<u32> = (0..nbt as u32).filter(|&b| kind[b as usize] == 2).collect();
    let bits: Vec<[u64; 8]> = per_node.par_iter().map(|&b| eval_brick(g, cols, method, b as usize)).collect();
    let mut table: Vec<u32> = kind.iter().map(|&k| if k == 1 { UNIFORM_IN } else { UNIFORM_OUT }).collect();
    for (s, &b) in per_node.iter().enumerate() {
        table[b as usize] = s as u32;
    }
    SignGrid { g: g.clone(), table, bits }
}

// ------------------------------------------------------------------------------------------------ exterior flood

/// Is the node segment from `p` to `p + e_a` crossed by an input triangle?
#[inline]
fn seg_crossed(cols: &[Columns; 3], a: usize, p: [usize; 3]) -> bool {
    let (u, v) = ((a + 1) % 3, (a + 2) % 3);
    cols[a].crossed(p[u], p[v], p[a])
}

/// Outside nodes the grid border cannot reach through outside nodes WITHOUT crossing an input triangle become
/// inside: enclosed cavities (the inside of a double shell, the hollow behind an inverted inner skin, bubbles) are
/// filled, also when the wall around them is thinner than a cell (the step from node to node checks the segment's
/// crossings, not only the nodes' signs). Returns the number of nodes filled.
pub fn fill_cavities(sg: &mut SignGrid, cols: &[Columns; 3]) -> u64 {
    #[derive(Clone, Copy)]
    enum Item {
        Brick(usize),
        Node([usize; 3]),
    }
    let g = sg.g.clone();
    let nbt = g.bricks();
    let mut seen_brick = vec![false; nbt];
    let mut ext: Vec<[u64; 8]> = vec![[0; 8]; sg.bits.len()];
    let mut q: VecDeque<Item> = VecDeque::new();
    let bidx = |p: [usize; 3]| g.brick_index([p[0] / BRICK, p[1] / BRICK, p[2] / BRICK]);
    // mark an outside node of a per-node brick as exterior; true when newly marked
    let mark = |sg: &SignGrid, ext: &mut Vec<[u64; 8]>, p: [usize; 3]| -> bool {
        let s = sg.table[bidx(p)] as usize;
        let l = local([p[0] % BRICK, p[1] % BRICK, p[2] % BRICK]);
        if sg.bits[s][l >> 6] >> (l & 63) & 1 == 1 || ext[s][l >> 6] >> (l & 63) & 1 == 1 {
            return false;
        }
        ext[s][l >> 6] |= 1 << (l & 63);
        true
    };
    // the step p -> np (6-neighbours): reach np's brick / node when the segment is not crossed
    let step = |sg: &SignGrid, ext: &mut Vec<[u64; 8]>, seen: &mut Vec<bool>, q: &mut VecDeque<Item>, p: [usize; 3], np: [usize; 3], a: usize| {
        let low = if np[a] < p[a] { np } else { p };
        let nb = bidx(np);
        match sg.table[nb] {
            UNIFORM_IN => {}
            UNIFORM_OUT => {
                if !seen[nb] && !seg_crossed(cols, a, low) {
                    seen[nb] = true;
                    q.push_back(Item::Brick(nb));
                }
            }
            _ => {
                if !seg_crossed(cols, a, low) && mark(sg, ext, np) {
                    q.push_back(Item::Node(np));
                }
            }
        }
    };
    // seeds: every brick on the grid border
    for b in 0..nbt {
        let bi = g.brick_ijk(b);
        if !(0..3).any(|k| bi[k] == 0 || bi[k] + 1 == g.nb[k]) {
            continue;
        }
        match sg.table[b] {
            UNIFORM_OUT => {
                seen_brick[b] = true;
                q.push_back(Item::Brick(b));
            }
            UNIFORM_IN => {}
            _ => {
                for lz in 0..BRICK {
                    for ly in 0..BRICK {
                        for lx in 0..BRICK {
                            let p = [bi[0] * BRICK + lx, bi[1] * BRICK + ly, bi[2] * BRICK + lz];
                            if (0..3).any(|k| p[k] == 0 || p[k] + 1 == g.n[k]) && mark(sg, &mut ext, p) {
                                q.push_back(Item::Node(p));
                            }
                        }
                    }
                }
            }
        }
    }
    while let Some(it) = q.pop_front() {
        match it {
            Item::Brick(b) => {
                // a uniform brick has no crossing between its own nodes: step from each node of each face
                let bi = g.brick_ijk(b);
                for a in 0..3 {
                    let (u, v) = ((a + 1) % 3, (a + 2) % 3);
                    for dir in [-1i64, 1] {
                        let x = bi[a] as i64 + dir;
                        if x < 0 || x >= g.nb[a] as i64 {
                            continue;
                        }
                        let la = if dir > 0 { BRICK - 1 } else { 0 };
                        for lv in 0..BRICK {
                            for lu in 0..BRICK {
                                let mut p = [0usize; 3];
                                p[a] = bi[a] * BRICK + la;
                                p[u] = bi[u] * BRICK + lu;
                                p[v] = bi[v] * BRICK + lv;
                                let mut np = p;
                                np[a] = (p[a] as i64 + dir) as usize;
                                step(sg, &mut ext, &mut seen_brick, &mut q, p, np, a);
                            }
                        }
                    }
                }
            }
            Item::Node(p) => {
                for a in 0..3 {
                    for dir in [-1i64, 1] {
                        let x = p[a] as i64 + dir;
                        if x < 0 || x >= g.n[a] as i64 {
                            continue;
                        }
                        let mut np = p;
                        np[a] = x as usize;
                        step(sg, &mut ext, &mut seen_brick, &mut q, p, np, a);
                    }
                }
            }
        }
    }
    let mut filled = 0u64;
    for (s, e) in ext.iter().enumerate() {
        for w in 0..8 {
            let add = !sg.bits[s][w] & !e[w];
            filled += add.count_ones() as u64;
            sg.bits[s][w] |= add;
        }
    }
    for b in 0..nbt {
        if sg.table[b] == UNIFORM_OUT && !seen_brick[b] {
            sg.table[b] = UNIFORM_IN;
            filled += BRICK_NODES as u64;
        }
    }
    filled
}

// ------------------------------------------------------------------------------------------------- thin shells

/// Mean wall thickness of the input in cells, `2 |V| / A` (V = signed volume about the grid centre, A = area, both in
/// grid space): for a closed double wall this is the thickness of the wall, for a solid it is of the order of the
/// part's radius. Summed in face order, so the value does not depend on the thread count.
pub fn mean_wall_cells(g: &Grid, gpos: &[V3], tris: &[[u32; 3]]) -> f64 {
    let c = g.n.map(|n| n as f64 * 0.5);
    let (mut vol6, mut area2) = (0.0f64, 0.0f64);
    for t in tris {
        let p = [sub(gpos[t[0] as usize], c), sub(gpos[t[1] as usize], c), sub(gpos[t[2] as usize], c)];
        vol6 += dot(p[0], cross(p[1], p[2]));
        area2 += norm2(cross(sub(p[1], p[0]), sub(p[2], p[0]))).sqrt();
    }
    if area2 > 0.0 {
        2.0 * (vol6.abs() / 6.0) / (area2 / 2.0)
    } else {
        0.0
    }
}

/// Spread line directions of [`fill_enclosed`], on top of the 3 principal axes of the surface.
const SPREAD_LINES: usize = 32;
/// A node with at least this many of the lines hitting the surface on both sides of it is enclosed...
const CLOSED_LINES: u8 = 4;
/// ...unless this many spread lines leave the body on both sides (two opposite openings). One principal axis that does
/// so is enough: it is the axis of a straight tube, however long.
const OPEN_LINES: u8 = 2;

/// The principal axes of the surface (eigenvectors of its area-weighted second moment, Jacobi rotations), summed in
/// face order. They turn with the body, so what is measured along them does not depend on how the input is turned.
fn principal_axes(gpos: &[V3], tris: &[[u32; 3]]) -> [V3; 3] {
    let (mut area, mut first, mut m) = (0.0f64, [0.0f64; 3], [[0.0f64; 3]; 3]);
    let o = tris.first().map_or([0.0; 3], |t| gpos[t[0] as usize]);
    for t in tris {
        let p = [sub(gpos[t[0] as usize], o), sub(gpos[t[1] as usize], o), sub(gpos[t[2] as usize], o)];
        let w = norm2(cross(sub(p[1], p[0]), sub(p[2], p[0]))).sqrt();
        let s: V3 = std::array::from_fn(|i| p[0][i] + p[1][i] + p[2][i]);
        area += w;
        for i in 0..3 {
            first[i] += w * s[i] / 3.0;
            for j in 0..3 {
                m[i][j] += w * (p[0][i] * p[0][j] + p[1][i] * p[1][j] + p[2][i] * p[2][j] + s[i] * s[j]) / 12.0;
            }
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] -= first[i] * first[j] / area.max(f64::MIN_POSITIVE);
        }
    }
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _sweep in 0..32 {
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            if m[i][j] == 0.0 {
                continue;
            }
            let th = 0.5 * (2.0 * m[i][j]).atan2(m[j][j] - m[i][i]);
            let (sn, cs) = th.sin_cos();
            for row in &mut m {
                (row[i], row[j]) = (cs * row[i] - sn * row[j], sn * row[i] + cs * row[j]);
            }
            let (ri, rj) = (m[i], m[j]);
            m[i] = std::array::from_fn(|k| cs * ri[k] - sn * rj[k]);
            m[j] = std::array::from_fn(|k| sn * ri[k] + cs * rj[k]);
            let (vi, vj) = (v[i], v[j]);
            v[i] = std::array::from_fn(|k| cs * vi[k] - sn * vj[k]);
            v[j] = std::array::from_fn(|k| sn * vi[k] + cs * vj[k]);
        }
    }
    v
}

/// The line directions: the principal axes, then [`SPREAD_LINES`] spread evenly over the half sphere (a Fibonacci
/// spiral) in the frame of those axes.
fn line_directions(f: [V3; 3]) -> Vec<V3> {
    let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    let spread = (0..SPREAD_LINES).map(|k| {
        let z = (k as f64 + 0.5) / SPREAD_LINES as f64;
        let (s, c) = (golden * k as f64).sin_cos();
        let r = (1.0 - z * z).sqrt();
        std::array::from_fn(|i| f[0][i] * r * c + f[1][i] * r * s + f[2][i] * z)
    });
    f.into_iter().chain(spread).collect()
}

/// Makes inside the outside nodes that the surface encloses: at least [`CLOSED_LINES`] straight lines through the node
/// hit the surface on both sides of it, and no line leaves the body on both sides (see [`OPEN_LINES`]). That is the
/// hollow of a shell with holes or one open side, which the flood reaches from outside; the channel between two
/// opposite openings stays, and so does everything outside a convex part. The lines turn with the body. One direction
/// is rasterised at a time. Returns the number of nodes filled.
pub fn fill_enclosed(sg: &mut SignGrid, cols: &[Columns; 3], gpos: &[V3], tris: &[[u32; 3]]) -> u64 {
    let g = sg.g.clone();
    // candidates: outside nodes with the surface on at least 3 of their 6 world axis rays
    let nodes: Vec<u64> = (0..g.bricks())
        .into_par_iter()
        .flat_map_iter(|b| {
            let mut out = Vec::new();
            if sg.table[b] == UNIFORM_IN {
                return out;
            }
            let bo = g.brick_ijk(b).map(|x| x * BRICK);
            for l in 0..BRICK_NODES {
                let p = [bo[0] + l % BRICK, bo[1] + (l / BRICK) % BRICK, bo[2] + l / (BRICK * BRICK)];
                if sg.inside(p[0], p[1], p[2]) {
                    continue;
                }
                let mut seen = 0;
                for (a, c) in cols.iter().enumerate() {
                    let (s, e) = c.range(p[(a + 1) % 3], p[(a + 2) % 3]);
                    if e > s {
                        seen += usize::from(c.kf[s] as usize <= p[a]) + usize::from(c.kf[e - 1] as usize > p[a]);
                    }
                }
                if seen >= 3 {
                    out.push(g.node_id(p[0], p[1], p[2]));
                }
            }
            out
        })
        .collect();
    if nodes.is_empty() {
        return 0;
    }
    // per candidate: lines closed at both ends, lines open at both ends (a principal axis counts as OPEN_LINES)
    let mut count = vec![[0u8; 2]; nodes.len()];
    for (k, d) in line_directions(principal_axes(gpos, tris)).into_iter().enumerate() {
        let open_weight = if k < 3 { OPEN_LINES } else { 1 };
        let least = if d[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let a = cross(d, least);
        let a = a.map(|x| x / norm2(a).sqrt());
        let basis = [a, cross(d, a), d];
        let turn = |p: V3| -> V3 { basis.map(|e| dot(e, p)) };
        let turned: Vec<V3> = gpos.par_iter().map(|&p| turn(p)).collect();
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for p in &turned {
            for i in 0..3 {
                lo[i] = lo[i].min(p[i]);
                hi[i] = hi[i].max(p[i]);
            }
        }
        let tg = Grid::new(lo, hi, 1.0, 2);
        let turned: Vec<V3> = turned.par_iter().map(|&p| tg.to_grid(p)).collect();
        let lines = build_columns(&tg, &turned, tris, 2);
        count.par_iter_mut().zip(nodes.par_iter()).for_each(|(n, &id)| {
            let q = tg.to_grid(turn(g.node_ijk(id).map(|x| x as f64)));
            let (u, v) = (q[0].round(), q[1].round());
            let (mut behind, mut ahead) = (false, false);
            if u >= 0.0 && v >= 0.0 && (u as usize) < tg.n[0] && (v as usize) < tg.n[1] {
                let (s, e) = lines.range(u as usize, v as usize);
                if e > s {
                    behind = f64::from(lines.kf[s]) - 0.5 < q[2];
                    ahead = f64::from(lines.kf[e - 1]) - 0.5 > q[2];
                }
            }
            if behind && ahead {
                n[0] = n[0].saturating_add(1);
            } else if !behind && !ahead {
                n[1] = n[1].saturating_add(open_weight);
            }
        });
    }
    let mut filled = 0u64;
    for (&id, n) in nodes.iter().zip(&count) {
        if n[0] >= CLOSED_LINES && n[1] < OPEN_LINES {
            let p = g.node_ijk(id);
            filled += u64::from(sg.set_inside(p[0], p[1], p[2]));
        }
    }
    filled
}

// ---------------------------------------------------------------------------------------------- band distance

/// Unsigned distance (grid units, clamped to `clamp`) from each node id in `nodes` to the surface in `bvh`
/// (built on grid-space positions).
pub fn node_distances(g: &Grid, bvh: &crate::bvh::Bvh, nodes: &[u64], clamp: f64) -> Vec<f32> {
    nodes
        .par_iter()
        .map(|&id| {
            let p = g.node_ijk(id).map(|x| x as f64);
            match bvh.closest(p) {
                Some(h) => h.dist2.sqrt().min(clamp) as f32,
                None => clamp as f32,
            }
        })
        .collect()
}
