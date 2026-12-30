//! FYM-P3: the fast first stage for huge inputs (tens of millions of faces): uniform-grid vertex clustering with a
//! quadric-optimal representative per cell, after
//!
//! - P. Lindstrom, "Out-of-core simplification of large polygonal models", SIGGRAPH 2000 (OOCS): one pass over the
//!   triangles; each triangle's area-weighted plane quadric is added to the cells of its three vertices; the cell's
//!   representative minimises the summed quadric; a triangle survives iff its three vertices fall in three
//!   different cells;
//! - J. Rossignac, P. Borrel, "Multi-resolution 3D approximations for rendering complex scenes", 1993 (the grid
//!   clustering itself).
//!
//! Choices here (documented in docs/API.md §prepass):
//! - the 3x3 system is solved by a truncated pseudo-inverse about the cell's vertex mean (eigenvalues below 1e-3 of
//!   the largest dropped, as Lindstrom does with the SVD), the result is clamped to the cell box, so every input vertex lies within one cell diagonal (`h * sqrt(3)`) of its representative:
//!   that is the reported world-unit error bound (`error_bound`); the measured maximum vertex displacement is
//!   reported too (`max_vertex_shift`);
//! - surviving triangles are de-duplicated: an unordered triple kept by both windings cancels pairwise (a collapsed
//!   thin sheet disappears instead of leaving two coincident faces), one face per net winding remains;
//! - output order: sorted by the rotated (smallest-first) cell triple, cells numbered in sorted grid-key order: the
//!   output depends only on the input mesh and the parameters, never on the thread count;
//! - cell size: `h0 = sqrt(2 * area / target)` (a closed surface sampled at h gives about `area / h^2` vertices,
//!   twice as many faces), then up to `max_passes - 1` corrections `h *= sqrt(faces_out / target)` while the result
//!   is more than 15 % off.
//!
//! The pre-pass never welds positions beyond the clustering itself and does not carry per-corner attributes
//! (reported as dropped by the callers that hold them).

use crate::math::*;
use crate::mesh::TriMesh;
use rayon::prelude::*;
use serde::Serialize;

/// Parameters of [`cluster_decimate`].
#[derive(Clone, Debug)]
pub struct ClusterParams {
    /// Wanted output face count (the grid is sized for it; the result lands within about 15 % when `max_passes > 1`).
    pub target_faces: usize,
    /// Fixed cell size in mesh units (skips the search); `None` = derive from `target_faces`.
    pub cell_size: Option<f64>,
    /// At most this many clustering passes for the cell-size search (>= 1).
    pub max_passes: usize,
    /// Manifold repair (default on): cells on a non-manifold / inconsistent (and, with `input_closed`, boundary) edge
    /// are re-clustered at half the cell size (at most [`REPAIR_ROUNDS`] rounds), past [`MAX_LEVEL`] left unclustered.
    pub keep_manifold: bool,
    /// The input is closed: a boundary edge in the output is a defect to repair. When false, the input's own
    /// boundary / non-manifold / inconsistent edges are found (on its f32 position weld) and such an output edge is a
    /// defect only where no input defect of that kind lies in both of its cells (FYM-P5 (c)).
    pub input_closed: bool,
    /// FYM-P5 (a): run the manifold test also on the f32 position-welded output (what the WATERTIGHT RULE checks).
    pub weld_check: bool,
    /// FYM-P5 (b): crease split: one representative per normal cluster inside a cell; vertex normals further apart
    /// than this angle (degrees) go to different clusters. `None` = one representative per cell (P3).
    pub crease_deg: Option<f64>,
    /// FYM-P5: the representative is clamped to its cell grown to this many cell sizes about the cell centre (1 = the
    /// cell box, Lindstrom-style bound; > 1 lets a corner / crease optimum just outside the cell stand). The error
    /// bound grows with it (`clamp_cells * h * sqrt(3)`).
    pub clamp_cells: f64,
}

impl Default for ClusterParams {
    fn default() -> Self {
        Self {
            target_faces: 1_500_000,
            cell_size: None,
            max_passes: 3,
            keep_manifold: true,
            input_closed: false,
            weld_check: true,
            crease_deg: None,
            clamp_cells: 1.0,
        }
    }
}

/// What [`cluster_decimate`] did.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ClusterReport {
    pub method: &'static str,
    pub faces_in: usize,
    pub vertices_in: usize,
    pub faces_out: usize,
    pub vertices_out: usize,
    pub target_faces: usize,
    pub cell_size: f64,
    pub passes: usize,
    /// World-unit bound: every input vertex is within this distance of its cell representative (cell diagonal).
    pub error_bound: f64,
    /// Measured: largest distance from an input vertex to its representative.
    pub max_vertex_shift: f64,
    /// Triangles dropped because two of their corners fell in the same cell.
    pub collapsed_faces: usize,
    /// Faces removed as duplicates (same cell triple): opposite windings cancel pairwise, equal windings merge.
    pub duplicate_faces: usize,
    /// Manifold repair: rounds run, bad edges before the first and after the last round, vertices refined below
    /// the base cell size, vertices left unclustered.
    pub repair_rounds: usize,
    pub bad_edges_first: usize,
    pub bad_edges_last: usize,
    pub refined_vertices: usize,
    pub unclustered_vertices: usize,
    /// FYM-P5 (a): repair rounds started by the position-weld test, and its first non-zero count (bad edges + faces
    /// that a weld of coincident representatives would drop).
    pub weld_check: bool,
    pub weld_rounds: usize,
    pub weld_bad_first: usize,
    /// FYM-P5 (b): the crease split angle and the grid cells that kept more than one representative.
    pub crease_deg: Option<f64>,
    pub split_cells: usize,
    /// FYM-P5 (c): the input's own boundary and non-manifold + inconsistent edges (f32 position weld; 0 and not
    /// computed for an input the caller marks closed).
    pub input_boundary_edges: usize,
    pub input_nonmanifold_edges: usize,
    pub seconds: f64,
}

/// Per-cell accumulators: plane quadric (10 coefficients) + vertex sum + count.
#[derive(Clone, Copy, Default)]
struct Acc {
    q: [f64; 10],
    s: [f64; 3],
    n: u32,
}

/// Symmetric 3x3 eigen-decomposition (cyclic Jacobi, fixed 12 sweeps): (eigenvalues, eigenvectors as columns).
pub(crate) fn sym_eigen(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..12 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        if off == 0.0 || !off.is_finite() {
            break;
        }
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            if a[p][q] == 0.0 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let t = if theta == 0.0 { 1.0 } else { t };
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for row in a.iter_mut() {
                let (akp, akq) = (row[p], row[q]);
                row[p] = c * akp - s * akq;
                row[q] = s * akp + c * akq;
            }
            let (rp, rq) = (a[p], a[q]);
            a[p] = std::array::from_fn(|k| c * rp[k] - s * rq[k]);
            a[q] = std::array::from_fn(|k| s * rp[k] + c * rq[k]);
            for row in v.iter_mut() {
                let (vkp, vkq) = (row[p], row[q]);
                row[p] = c * vkp - s * vkq;
                row[q] = s * vkp + c * vkq;
            }
        }
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}

/// The cell representative (Lindstrom 2000): argmin of the cell quadric by a truncated pseudo-inverse about the
/// vertex mean `c` (eigenvalues below 1e-3 of the largest are dropped, so a flat cell keeps `c`'s tangential position
/// and an edge cell slides only along the edge), clamped to the cell box `[blo, blo + h]`.
fn representative(a: &Acc, blo: V3, h: f64, grow: f64) -> V3 {
    let c = scale(a.s, 1.0 / a.n.max(1) as f64);
    let q = &a.q;
    let am = [[q[0], q[1], q[2]], [q[1], q[4], q[5]], [q[2], q[5], q[7]]];
    let b = [q[3], q[6], q[8]];
    // x = c + y, minimise y^T A y + 2 y^T (A c + b)
    let g = [dot(am[0], c) + b[0], dot(am[1], c) + b[1], dot(am[2], c) + b[2]];
    let (ev, vecs) = sym_eigen(am);
    let lmax = ev.iter().fold(0.0f64, |m, &x| m.max(x.abs()));
    let mut p = c;
    if lmax > 0.0 && lmax.is_finite() {
        for (k, &lk) in ev.iter().enumerate() {
            if lk.abs() > 1e-3 * lmax {
                let e = [vecs[0][k], vecs[1][k], vecs[2][k]];
                let t = -dot(e, g) / lk;
                if t.is_finite() {
                    p = add(p, scale(e, t));
                }
            }
        }
    }
    let g = 0.5 * (grow - 1.0) * h;
    std::array::from_fn(|k| p[k].clamp(blo[k] - g, blo[k] + h + g))
}

const BITS: u32 = 20;
const AXIS_MAX: i64 = (1 << BITS) - 1;
/// Deepest refinement level of the manifold repair; a vertex past it becomes its own cell (unclustered).
pub const MAX_LEVEL: u8 = 7;
const UNIQUE: u8 = u8::MAX;
/// At most this many repair rounds (each one clustering pass + one edge table).
pub const REPAIR_ROUNDS: usize = 32;
/// From this repair round on, the vertices of a bad cell are left unclustered at once.
pub const REPAIR_ESCALATE: usize = 4;
/// FYM-P5 crease split: at most this many normal clusters (representatives) per grid cell.
pub const MAX_SUB: usize = 4;
/// Input-defect flags per (position-welded) input vertex: on a boundary edge / on a non-manifold or inconsistent edge.
const F_BND: u8 = 1;
const F_NM: u8 = 2;
/// ... and a pinch vertex (more than one face fan around it: two sheets touching at a vertex).
const F_PINCH: u8 = 4;

/// Pinch vertices of `tris` (ids < `n`): the faces around a vertex fall into more than one fan (faces joined across
/// the vertex's manifold edges). Corner union-find over the edges with exactly two faces; O(faces).
fn pinch_vertices(tris: &[[u32; 3]], et: &crate::edges::EdgeTable, n: usize) -> Vec<bool> {
    let mut dsu = crate::edges::Dsu::new(3 * tris.len());
    let corner = |f: usize, v: u32| -> u32 {
        let t = &tris[f];
        let j = if t[0] == v { 0 } else if t[1] == v { 1 } else { 2 };
        (3 * f + j) as u32
    };
    for e in 0..et.len() {
        if e & 0xFFFF == 0 {
            crate::progress::checkpoint();
        }
        let inc = et.incidences(e);
        if inc.len() != 2 {
            continue;
        }
        let (a, b) = crate::edges::unkey(et.keys[e]);
        let (f1, f2) = ((inc[0] >> 2) as usize, (inc[1] >> 2) as usize);
        dsu.union(corner(f1, a), corner(f2, a));
        dsu.union(corner(f1, b), corner(f2, b));
    }
    let mut first = vec![u32::MAX; n];
    let mut pinch = vec![false; n];
    for (f, t) in tris.iter().enumerate() {
        if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
            continue;
        }
        for (j, &v) in t.iter().enumerate() {
            let r = dsu.find((3 * f + j) as u32);
            let s = &mut first[v as usize];
            if *s == u32::MAX {
                *s = r;
            } else if *s != r {
                pinch[v as usize] = true;
            }
        }
    }
    pinch
}

/// Grid part of a cell key: `(level << 60) | ix << 40 | iy << 20 | iz` at cell size `h / 2^level`, or `(15 << 60) | w`
/// for an unclustered vertex (`w` = its position-welded id, so coincident input vertices stay one vertex).
fn grid_key(p: &V3, w: u32, lo: V3, h: f64, level: u8) -> u64 {
    if level == UNIQUE {
        return (15u64 << 60) | w as u64;
    }
    let hl = h / (1u64 << level) as f64;
    let c: [i64; 3] = std::array::from_fn(|k| ((p[k] - lo[k]) / hl).floor().clamp(0.0, AXIS_MAX as f64) as i64);
    ((level as u64) << 60) | ((c[0] as u64) << (2 * BITS)) | ((c[1] as u64) << BITS) | c[2] as u64
}

/// Cell box (lower corner, size) of a key (grid key << 8 | normal-cluster index); `None` for an unclustered vertex.
fn cell_box(k: u128, lo: V3, h: f64) -> Option<(V3, f64)> {
    let k = (k >> 8) as u64;
    let level = (k >> 60) as u8;
    if level == 15 {
        return None;
    }
    let hl = h / (1u64 << level) as f64;
    let mask = (1u64 << BITS) - 1;
    let c = [(k >> (2 * BITS)) & mask, (k >> BITS) & mask, k & mask];
    Some(([lo[0] + c[0] as f64 * hl, lo[1] + c[1] as f64 * hl, lo[2] + c[2] as f64 * hl], hl))
}

/// The f32 position key of the WATERTIGHT RULE's weld (`watertight::position_welded`): +0.0 and -0.0 are one.
fn fkey(p: &V3) -> [u32; 3] {
    let k = |x: f64| {
        let f = x as f32;
        if f == 0.0 { 0u32 } else { f.to_bits() }
    };
    [k(p[0]), k(p[1]), k(p[2])]
}

/// Position-welded ids (bit-identical f32 positions share one id), numbered in sorted key order: (id per point, count).
fn weld_ids(pos: &[V3]) -> (Vec<u32>, usize) {
    let mut idx: Vec<u32> = (0..pos.len() as u32).collect();
    idx.par_sort_unstable_by_key(|&v| (fkey(&pos[v as usize]), v));
    let mut wid = vec![0u32; pos.len()];
    let mut n = 0usize;
    let mut prev: Option<[u32; 3]> = None;
    for &v in &idx {
        let k = fkey(&pos[v as usize]);
        if prev != Some(k) {
            n += 1;
            prev = Some(k);
        }
        wid[v as usize] = (n - 1) as u32;
    }
    (wid, n)
}

/// Classify the edges of `tris` (ids < `n`): per id the defect flags, and (boundary, non-manifold + inconsistent) counts.
fn defect_flags(tris: &[[u32; 3]], n: usize) -> (Vec<u8>, usize, usize) {
    let et = crate::edges::EdgeTable::build(tris);
    let mut fl = vec![0u8; n];
    let (mut nb, mut nn) = (0usize, 0usize);
    for e in 0..et.len() {
        if e & 0xFFFF == 0 {
            crate::progress::checkpoint();
        }
        let f = edge_defect(tris, et.incidences(e));
        if f != 0 {
            if f == F_BND {
                nb += 1;
            } else {
                nn += 1;
            }
            let (a, b) = crate::edges::unkey(et.keys[e]);
            fl[a as usize] |= f;
            fl[b as usize] |= f;
        }
    }
    for (v, &pv) in pinch_vertices(tris, &et, n).iter().enumerate() {
        if pv {
            fl[v] |= F_PINCH;
        }
    }
    (fl, nb, nn)
}

/// Defect of one edge from its incidences: `F_BND` (1 face), `F_NM` (> 2 faces, or 2 faces running the same direction),
/// 0 (manifold, consistently wound).
fn edge_defect(tris: &[[u32; 3]], inc: &[u32]) -> u8 {
    match inc.len() {
        1 => F_BND,
        2 => {
            let dir = |x: u32| tris[(x >> 2) as usize][(x & 3) as usize];
            if dir(inc[0]) == dir(inc[1]) { F_NM } else { 0 }
        }
        _ => F_NM,
    }
}

/// One clustering of `m` with per-vertex refinement levels: sorted cell keys, vertex -> cell, the surviving
/// de-duplicated cell triangles.
struct Cells {
    keys: Vec<u128>,
    vcell: Vec<u32>,
    tris: Vec<[u32; 3]>,
    collapsed: usize,
    duplicates: usize,
    /// grid cells holding more than one normal cluster (crease split)
    split_cells: usize,
}

/// What the clustering needs about the input beyond positions and triangles.
struct Ctx<'a> {
    used: &'a [bool],
    wid: &'a [u32],
    /// crease split: unit (ring-smoothed) normal per welded id + cos of the split angle
    crease: Option<(&'a [[f32; 3]], f32)>,
}

fn cluster_cells(m: &TriMesh, cx: &Ctx, lo: V3, h: f64, level: &[u8]) -> Cells {
    let used = cx.used;
    let gkey: Vec<u64> =
        m.positions.par_iter().enumerate().map(|(v, p)| grid_key(p, cx.wid[v], lo, h, level[v])).collect();
    // crease split (FYM-P5): one representative per smooth sheet inside a grid cell (multiple quadrics per cell by
    // normal cluster: Lindstrom 2000 sec. 5 notes; normal-clustered cells as in Shaffer and Garland 2001). The vertex
    // normals are ring-smoothed (`smoothed_normals`), so per-vertex noise averages out while two sheets of a thin part
    // keep opposite normals; inside a cell the vertices are grouped greedily in vertex order (seed = first vertex of a
    // group, a vertex joins the first seed within the angle, at most MAX_SUB groups, then the closest seed)
    let mut sub = vec![0u8; m.n_verts()];
    let mut split_cells = 0usize;
    if let Some((nrm, cosv)) = cx.crease {
        let mut order: Vec<u32> =
            (0..m.n_verts() as u32).filter(|&v| used[v as usize] && level[v as usize] != UNIQUE).collect();
        order.par_sort_unstable_by_key(|&v| (gkey[v as usize], v));
        let mut i = 0usize;
        let mut seeds: Vec<[f32; 3]> = Vec::with_capacity(MAX_SUB);
        while i < order.len() {
            let g = gkey[order[i] as usize];
            seeds.clear();
            let mut j = i;
            while j < order.len() && gkey[order[j] as usize] == g {
                let v = order[j] as usize;
                let n = nrm[cx.wid[v] as usize];
                let d = |s: &[f32; 3]| s[0] * n[0] + s[1] * n[1] + s[2] * n[2];
                let s = match seeds.iter().position(|s| d(s) >= cosv) {
                    Some(s) => s,
                    None if seeds.len() < MAX_SUB => {
                        seeds.push(n);
                        seeds.len() - 1
                    }
                    None => {
                        let mut best = 0usize;
                        for (q, sd) in seeds.iter().enumerate() {
                            if d(sd) > d(&seeds[best]) {
                                best = q;
                            }
                        }
                        best
                    }
                };
                sub[v] = s as u8;
                j += 1;
            }
            split_cells += (seeds.len() > 1) as usize;
            i = j;
        }
    }
    let vkey: Vec<u128> = gkey.par_iter().zip(sub.par_iter()).map(|(&g, &s)| ((g as u128) << 8) | s as u128).collect();
    drop(gkey);
    drop(sub);
    let mut keys: Vec<u128> = vkey.iter().zip(used).filter(|(_, &u)| u).map(|(&k, _)| k).collect();
    keys.par_sort_unstable();
    keys.dedup();
    let vcell: Vec<u32> =
        vkey.par_iter().map(|k| keys.binary_search(k).map(|i| i as u32).unwrap_or(u32::MAX)).collect();
    drop(vkey);
    // surviving triangles, rotated smallest-first (winding kept)
    let mut collapsed = 0usize;
    let mut ct: Vec<[u32; 3]> = Vec::with_capacity(m.n_faces() / 4);
    for (f, t) in m.triangles.iter().enumerate() {
        if f & 0xFFFF == 0 {
            crate::progress::checkpoint(); // FYM-I14: the serial face loop of a 20 M-face pass
        }
        let c = [vcell[t[0] as usize], vcell[t[1] as usize], vcell[t[2] as usize]];
        if c[0] == c[1] || c[1] == c[2] || c[0] == c[2] {
            collapsed += 1;
            continue;
        }
        let r = if c[0] < c[1] && c[0] < c[2] {
            c
        } else if c[1] < c[2] {
            [c[1], c[2], c[0]]
        } else {
            [c[2], c[0], c[1]]
        };
        ct.push(r);
    }
    // group by unordered triple: key (a, min(b, c), max(b, c)); winding sign = b < c
    ct.par_sort_unstable_by_key(|t| (t[0], t[1].min(t[2]), t[1].max(t[2]), t[1] > t[2]));
    let mut tris: Vec<[u32; 3]> = Vec::with_capacity(ct.len());
    let mut i = 0;
    let mut duplicates = 0usize;
    while i < ct.len() {
        let g = (ct[i][0], ct[i][1].min(ct[i][2]), ct[i][1].max(ct[i][2]));
        let mut j = i;
        let (mut pos, mut neg) = (0usize, 0usize);
        while j < ct.len() && (ct[j][0], ct[j][1].min(ct[j][2]), ct[j][1].max(ct[j][2])) == g {
            if ct[j][1] < ct[j][2] {
                pos += 1;
            } else {
                neg += 1;
            }
            j += 1;
        }
        let keep = if pos > neg {
            Some([g.0, g.1, g.2])
        } else if neg > pos {
            Some([g.0, g.2, g.1])
        } else {
            None
        };
        duplicates += (j - i) - keep.is_some() as usize;
        tris.extend(keep);
        i = j;
    }
    Cells { keys, vcell, tris, collapsed, duplicates, split_cells }
}

/// Input-defect flags per cell (OR over its vertices); all zero for a closed input.
fn cell_flags(c: &Cells, cx: &Ctx, vflag: Option<&[u8]>) -> Vec<u8> {
    let mut cf = vec![0u8; c.keys.len()];
    if let Some(vf) = vflag {
        for (v, &cv) in c.vcell.iter().enumerate() {
            if cv != u32::MAX && cx.used[v] {
                cf[cv as usize] |= vf[cx.wid[v] as usize];
            }
        }
    }
    cf
}

/// Is an output edge with defect `d` between cells (or welded vertices) with input flags `fa`, `fb` a new defect? A
/// boundary edge is allowed only between two cells that hold input boundary vertices, a non-manifold / inconsistent
/// edge only between two cells that hold such input vertices (FYM-P5 (c): the pre-pass never adds a defect kind
/// where the input had none).
fn is_new_defect(d: u8, fa: u8, fb: u8) -> bool {
    d != 0 && (fa & fb & d) == 0
}

/// Cells on a new defect edge (by cell id). Returns (mask, number of bad edges).
fn bad_cells(tris: &[[u32; 3]], cflag: &[u8]) -> (Vec<bool>, usize) {
    let et = crate::edges::EdgeTable::build(tris);
    let mut bad = vec![false; cflag.len()];
    let mut n = 0usize;
    for e in 0..et.len() {
        if e & 0xFFFF == 0 {
            crate::progress::checkpoint();
        }
        let (a, b) = crate::edges::unkey(et.keys[e]);
        if is_new_defect(edge_defect(tris, et.incidences(e)), cflag[a as usize], cflag[b as usize]) {
            n += 1;
            bad[a as usize] = true;
            bad[b as usize] = true;
        }
    }
    // FYM-P5 (a): a pinch vertex (two sheets touching at one representative) is closed by the edge test but not a
    // manifold: the QEM's pinch split and the position weld then make non-manifold edges out of it
    for (x, &pv) in pinch_vertices(tris, &et, cflag.len()).iter().enumerate() {
        if pv && cflag[x] & F_PINCH == 0 {
            n += 1;
            bad[x] = true;
        }
    }
    (bad, n)
}

/// FYM-P5 (a): the same test on the f32 position-welded output (what `watertight::topo_summary` sees): two cells whose
/// representatives coincide in f32 are one vertex there, and a face that loses a corner to that weld disappears.
/// Cells of such faces and of new defect edges after the weld are bad. Returns (mask, bad edges + collapsed faces).
fn weld_bad_cells(c: &Cells, reps: &[V3], cflag: &[u8]) -> (Vec<bool>, usize) {
    let (wc, nw) = weld_ids(reps);
    let mut wflag = vec![0u8; nw];
    for (k, &w) in wc.iter().enumerate() {
        wflag[w as usize] |= cflag[k];
    }
    let mut bad = vec![false; c.keys.len()];
    let mut n = 0usize;
    let wt: Vec<[u32; 3]> = c.tris.iter().map(|t| [wc[t[0] as usize], wc[t[1] as usize], wc[t[2] as usize]]).collect();
    for (t, w) in c.tris.iter().zip(&wt) {
        if w[0] == w[1] || w[1] == w[2] || w[0] == w[2] {
            n += 1;
            for &x in t {
                bad[x as usize] = true;
            }
        }
    }
    let et = crate::edges::EdgeTable::build(&wt);
    let mut badw = vec![false; nw];
    for e in 0..et.len() {
        if e & 0xFFFF == 0 {
            crate::progress::checkpoint();
        }
        let (a, b) = crate::edges::unkey(et.keys[e]);
        if is_new_defect(edge_defect(&wt, et.incidences(e)), wflag[a as usize], wflag[b as usize]) {
            n += 1;
            badw[a as usize] = true;
            badw[b as usize] = true;
        }
    }
    for (x, &pv) in pinch_vertices(&wt, &et, nw).iter().enumerate() {
        if pv && wflag[x] & F_PINCH == 0 {
            n += 1;
            badw[x] = true;
        }
    }
    for (k, &w) in wc.iter().enumerate() {
        bad[k] |= badw[w as usize];
    }
    (bad, n)
}

/// Representatives: the quadric optimum per cell (Lindstrom 2000), the welded position for an unclustered one.
fn representatives(m: &TriMesh, used: &[bool], lo: V3, h: f64, c: &Cells, grow: f64) -> Vec<V3> {
    let mut acc = vec![Acc::default(); c.keys.len()];
    for (v, p) in m.positions.iter().enumerate() {
        if used[v] {
            let a = &mut acc[c.vcell[v] as usize];
            a.s = add(a.s, *p);
            a.n += 1;
        }
    }
    for (f, t) in m.triangles.iter().enumerate() {
        if f & 0xFFFF == 0 {
            crate::progress::checkpoint();
        }
        let (a, b, cc) = (m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]);
        let nr = cross(sub(b, a), sub(cc, a)); // |nr| = 2 area
        let l = norm(nr);
        if l <= 0.0 || !l.is_finite() {
            continue;
        }
        let n = scale(nr, 1.0 / l);
        let d = -dot(n, a);
        let w = 0.5 * l; // area weight
        let pq = [
            n[0] * n[0] * w,
            n[0] * n[1] * w,
            n[0] * n[2] * w,
            n[0] * d * w,
            n[1] * n[1] * w,
            n[1] * n[2] * w,
            n[1] * d * w,
            n[2] * n[2] * w,
            n[2] * d * w,
            d * d * w,
        ];
        for &v in t {
            let q = &mut acc[c.vcell[v as usize] as usize].q;
            for (qi, pi) in q.iter_mut().zip(&pq) {
                *qi += pi;
            }
        }
    }
    c.keys
        .par_iter()
        .zip(acc.par_iter())
        .map(|(&k, a)| match cell_box(k, lo, h) {
            Some((blo, hl)) => representative(a, blo, hl, grow),
            None => scale(a.s, 1.0 / a.n.max(1) as f64),
        })
        .collect()
}

/// The measured largest vertex shift and the compacted mesh.
fn finish(m: &TriMesh, reps: Vec<V3>, c: Cells) -> (TriMesh, f64) {
    let max_shift = m
        .positions
        .par_iter()
        .zip(c.vcell.par_iter())
        .filter(|(_, &cv)| cv != u32::MAX)
        .map(|(p, &cv)| dist(*p, reps[cv as usize]))
        .reduce(|| 0.0, f64::max);
    // compact: drop cells no surviving face uses (order of cells kept)
    let mut tris = c.tris;
    let mut newid = vec![u32::MAX; reps.len()];
    for t in &tris {
        for &x in t {
            newid[x as usize] = 0;
        }
    }
    let mut pos: Vec<V3> = Vec::new();
    for (x, id) in newid.iter_mut().enumerate() {
        if *id == 0 {
            *id = pos.len() as u32;
            pos.push(reps[x]);
        }
    }
    for t in tris.iter_mut() {
        for x in t.iter_mut() {
            *x = newid[*x as usize];
        }
    }
    (TriMesh::new(pos, tris), max_shift)
}

/// Rings of smoothing of the crease split's vertex normals.
pub const NORMAL_RINGS: usize = 2;

/// Unit vertex normals per welded id for the crease split: the area-weighted normal, then `NORMAL_RINGS` passes that
/// replace each vertex's sum by the sum over its triangles' corners (one ring wider per pass, no adjacency structure):
/// noise of single vertices averages out, two sheets of a thin part (no shared triangles) keep their own normals.
fn smoothed_normals(m: &TriMesh, wid: &[u32], nw: usize) -> Vec<[f32; 3]> {
    let mut acc = vec![[0.0f32; 3]; nw];
    for (f, t) in m.triangles.iter().enumerate() {
        if f & 0xFFFF == 0 {
            crate::progress::checkpoint();
        }
        let (a, b, c) = (m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]);
        let l = norm(sub(b, a)).max(norm(sub(c, a))).max(1e-300);
        // scale by the longest edge so f32 keeps the direction of tiny triangles
        let nr = scale(cross(sub(b, a), sub(c, a)), 1.0 / l);
        if !(nr[0].is_finite() && nr[1].is_finite() && nr[2].is_finite()) {
            continue;
        }
        for &v in t {
            for (sk, nk) in acc[wid[v as usize] as usize].iter_mut().zip(nr) {
                *sk += nk as f32;
            }
        }
    }
    for _ in 0..NORMAL_RINGS {
        let mut nx = vec![[0.0f32; 3]; nw];
        for (f, t) in m.triangles.iter().enumerate() {
            if f & 0xFFFF == 0 {
                crate::progress::checkpoint();
            }
            let w = [wid[t[0] as usize] as usize, wid[t[1] as usize] as usize, wid[t[2] as usize] as usize];
            let unit = |x: [f32; 3]| {
                let l = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
                if l > 0.0 && l.is_finite() { [x[0] / l, x[1] / l, x[2] / l] } else { [0.0; 3] }
            };
            let (p, q, r) = (unit(acc[w[0]]), unit(acc[w[1]]), unit(acc[w[2]]));
            let s3 = [p[0] + q[0] + r[0], p[1] + q[1] + r[1], p[2] + q[2] + r[2]];
            for &x in &w {
                for (sk, nk) in nx[x].iter_mut().zip(s3) {
                    *sk += nk;
                }
            }
        }
        acc = nx;
    }
    acc.par_iter()
        .map(|x| {
            let l = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
            if l > 0.0 && l.is_finite() { [x[0] / l, x[1] / l, x[2] / l] } else { [0.0; 3] }
        })
        .collect()
}

/// Grid vertex clustering (Lindstrom 2000) to about `p.target_faces` faces. A mesh already at or below the target is
/// returned unchanged (`passes = 0`).
pub fn cluster_decimate(m: &TriMesh, p: &ClusterParams) -> crate::Result<(TriMesh, ClusterReport)> {
    let t0 = std::time::Instant::now();
    let mut rep = ClusterReport {
        method: "grid_cluster_qem (Lindstrom 2000)",
        faces_in: m.n_faces(),
        vertices_in: m.n_verts(),
        target_faces: p.target_faces,
        crease_deg: p.crease_deg,
        weld_check: p.weld_check,
        ..Default::default()
    };
    if p.target_faces == 0 {
        return Err(crate::Error::Invalid("prepass: target_faces must be >= 1".into()));
    }
    if !(p.clamp_cells >= 1.0 && p.clamp_cells <= 4.0) {
        return Err(crate::Error::Invalid(format!("prepass: clamp_cells {} must be in [1, 4]", p.clamp_cells)));
    }
    if let Some(a) = p.crease_deg {
        if !(a > 0.0 && a < 180.0) {
            return Err(crate::Error::Invalid(format!("prepass: crease_deg {a} must be in (0, 180)")));
        }
    }
    if m.n_faces() <= p.target_faces && p.cell_size.is_none() {
        rep.faces_out = m.n_faces();
        rep.vertices_out = m.n_verts();
        rep.seconds = t0.elapsed().as_secs_f64();
        return Ok((m.clone(), rep));
    }
    // hostile input: an index past the vertex list would panic in the `used` / `vcell` lookups below
    if let Some(f) = m.triangles.iter().position(|t| t.iter().any(|&v| v as usize >= m.n_verts())) {
        return Err(crate::Error::Invalid(format!(
            "prepass: face {f} has a vertex index out of range for {} vertices",
            m.n_verts()
        )));
    }
    let (lo, hi) = m.bbox();
    // the finest refinement level must still fit the key's 20 bits per axis
    let extent = (0..3).map(|k| hi[k] - lo[k]).fold(0.0f64, f64::max);
    // FYM-P5v: far from the origin (where 1 ULP of world-space f32 exceeds 1e-5 of the bbox extent, e.g. +10,000 units on
    // a metre- or centimetre-scale model), world-space f32 keys in `weld_ids` and world-space plane offsets `d = -dot(n, a)`
    // in `representatives` lose precision and weld distinct fine vertices together; recentring by `lo` keeps every f32 weld
    // and quadric solve invariant to world translation without allocating on normal origin-centred meshes.
    let max_abs = (0..3).map(|k| lo[k].abs().max(hi[k].abs())).fold(0.0f64, f64::max);
    let far_offset = extent > 0.0 && (max_abs as f32 * f32::EPSILON) as f64 > 1e-5 * extent;
    let local_mesh;
    let (work, work_lo): (&TriMesh, V3) = if far_offset {
        local_mesh = TriMesh::new(m.positions.iter().map(|q| sub(*q, lo)).collect(), m.triangles.clone());
        (&local_mesh, [0.0; 3])
    } else {
        (m, lo)
    };
    let area = work.area();
    let mut h = match p.cell_size {
        Some(h) if h > 0.0 && h.is_finite() => h,
        Some(h) => return Err(crate::Error::Invalid(format!("prepass: cell_size {h} must be finite and > 0"))),
        None => (2.0 * area / p.target_faces as f64).sqrt(),
    };
    if !(h > 0.0 && h.is_finite()) {
        return Err(crate::Error::Invalid("prepass: the mesh has zero area".into()));
    }
    let min_h = extent * (1u64 << MAX_LEVEL) as f64 / (AXIS_MAX - 1) as f64;
    if h < min_h {
        h = min_h;
    }
    let mut used = vec![false; work.n_verts()];
    for t in &work.triangles {
        for &v in t {
            used[v as usize] = true;
        }
    }
    // position weld of the input (f32 keys, as the WATERTIGHT RULE): unclustered vertices keep their welded id, and an
    // open / non-manifold input's own defects are allowed where they already are (FYM-P5 (c))
    let (wid, nw) = weld_ids(&work.positions);
    let vflag: Option<Vec<u8>> = if p.input_closed && p.keep_manifold {
        None
    } else {
        let wt: Vec<[u32; 3]> =
            work.triangles.iter().map(|t| [wid[t[0] as usize], wid[t[1] as usize], wid[t[2] as usize]]).collect();
        let (fl, nb, nn) = defect_flags(&wt, nw);
        rep.input_boundary_edges = nb;
        rep.input_nonmanifold_edges = nn;
        Some(fl)
    };
    let nrm = p.crease_deg.map(|_| smoothed_normals(work, &wid, nw));
    let cx = Ctx {
        used: &used,
        wid: &wid,
        crease: nrm.as_deref().map(|n| (n, p.crease_deg.unwrap_or(90.0).to_radians().cos() as f32)),
    };
    let mut level = vec![0u8; work.n_verts()];
    let passes = if p.cell_size.is_some() { 1 } else { p.max_passes.max(1) };
    let mut best: Option<(Cells, f64)> = None;
    let off_of = |f: usize| (f as f64 / p.target_faces as f64 - 1.0).abs();
    // FYM-I14 progress: one unit per clustering pass and per repair round (an upper bound: both loops may stop early)
    let units = passes + if p.keep_manifold { REPAIR_ROUNDS + 1 } else { 0 } + 1;
    let mut unit = 0usize;
    for k in 0..passes {
        crate::progress::tick(unit, units);
        unit += 1;
        let c = cluster_cells(work, &cx, work_lo, h, &level);
        rep.passes = k + 1;
        let f = c.tris.len();
        let better = best.as_ref().is_none_or(|(b, _)| off_of(f) < off_of(b.tris.len()));
        let used_h = h;
        h = if f > 0 { (h * (f as f64 / p.target_faces as f64).sqrt()).max(min_h) } else { (h * 0.5).max(min_h) };
        let done = off_of(f) <= 0.15;
        if better {
            best = Some((c, used_h));
        }
        if done {
            break;
        }
    }
    let (mut c, hb) = best.expect("at least one pass");
    // manifold repair: cells on a bad edge are split (half the cell size) and clustered again, at most REPAIR_ROUNDS
    // rounds; a vertex past MAX_LEVEL stays unclustered (its original position), so the input's own topology is the
    // limit. FYM-P5: once the cell-id test is clean, the same test runs on the f32 position-welded output (coincident
    // representatives), and a round that cannot refine any vertex ends the repair.
    let mut reps: Option<Vec<V3>> = None;
    if p.keep_manifold {
        for round in 0..=REPAIR_ROUNDS {
            crate::progress::tick(unit, units);
            unit += 1;
            let cflag = cell_flags(&c, &cx, vflag.as_deref());
            let (mut bad, mut n_bad) = bad_cells(&c.tris, &cflag);
            let mut by_weld = false;
            if round == 0 {
                rep.bad_edges_first = n_bad;
            }
            if n_bad == 0 && p.weld_check {
                let r = representatives(work, &used, work_lo, hb, &c, p.clamp_cells);
                (bad, n_bad) = weld_bad_cells(&c, &r, &cflag);
                by_weld = true;
                if n_bad > 0 && rep.weld_rounds == 0 {
                    rep.weld_bad_first = n_bad;
                }
                reps = Some(r);
            }
            rep.bad_edges_last = n_bad;
            if n_bad == 0 || round == REPAIR_ROUNDS {
                break;
            }
            // first rounds: one level finer; from round REPAIR_ESCALATE on a bad cell's vertices stay unclustered at
            // once (the repair then grows by one ring of cells per round instead of creeping one level at a time)
            let escalate = round >= REPAIR_ESCALATE;
            let mut changed = false;
            for (v, lv) in level.iter_mut().enumerate() {
                let cv = c.vcell[v];
                if used[v] && cv != u32::MAX && bad[cv as usize] && *lv != UNIQUE {
                    *lv = if escalate || *lv >= MAX_LEVEL { UNIQUE } else { *lv + 1 };
                    changed = true;
                }
            }
            if !changed {
                break;
            }
            rep.repair_rounds += 1;
            rep.weld_rounds += by_weld as usize;
            reps = None;
            c = cluster_cells(work, &cx, work_lo, hb, &level);
        }
        rep.refined_vertices = level.iter().filter(|&&l| l != 0).count();
        rep.unclustered_vertices = level.iter().filter(|&&l| l == UNIQUE).count();
    }
    rep.collapsed_faces = c.collapsed;
    rep.duplicate_faces = c.duplicates;
    rep.split_cells = c.split_cells;
    crate::progress::tick(units - 1, units);
    let reps = match reps {
        Some(r) => r,
        None => representatives(work, &used, work_lo, hb, &c, p.clamp_cells),
    };
    let (mut out, max_shift) = finish(work, reps, c);
    if far_offset {
        for q in &mut out.positions {
            *q = add(*q, lo);
        }
    }
    rep.cell_size = hb;
    rep.error_bound = p.clamp_cells.max(1.0) * hb * 3f64.sqrt();
    rep.max_vertex_shift = max_shift;
    rep.faces_out = out.n_faces();
    rep.vertices_out = out.n_verts();
    rep.seconds = t0.elapsed().as_secs_f64();
    Ok((out, rep))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// n x n grid of quads (2 triangles each) on the plane z = 0.3 x + 0.2 y, unit square.
    fn tilted_plane(n: usize) -> TriMesh {
        let mut pos = Vec::new();
        for j in 0..=n {
            for i in 0..=n {
                let (x, y) = (i as f64 / n as f64, j as f64 / n as f64);
                pos.push([x, y, 0.3 * x + 0.2 * y]);
            }
        }
        let id = |i: usize, j: usize| (j * (n + 1) + i) as u32;
        let mut t = Vec::new();
        for j in 0..n {
            for i in 0..n {
                t.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
                t.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
        TriMesh::new(pos, t)
    }

    /// Axis-aligned cube [0,1]^3 with each face split n x n (closed, outward winding).
    pub(crate) fn split_cube(n: usize) -> TriMesh {
        let mut m = TriMesh::default();
        let faces: [(V3, V3, V3); 6] = [
            ([0., 0., 0.], [0., 1., 0.], [1., 0., 0.]),
            ([0., 0., 1.], [1., 0., 0.], [0., 1., 0.]),
            ([0., 0., 0.], [1., 0., 0.], [0., 0., 1.]),
            ([0., 1., 0.], [0., 0., 1.], [1., 0., 0.]),
            ([0., 0., 0.], [0., 0., 1.], [0., 1., 0.]),
            ([1., 0., 0.], [0., 1., 0.], [0., 0., 1.]),
        ];
        let mut map = std::collections::HashMap::new();
        for (o, u, v) in faces {
            let mut id = |p: V3, m: &mut TriMesh| -> u32 {
                let k = [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
                *map.entry(k).or_insert_with(|| {
                    m.positions.push(p);
                    (m.positions.len() - 1) as u32
                })
            };
            let at = |i: usize, j: usize| -> V3 {
                let (a, b) = (i as f64 / n as f64, j as f64 / n as f64);
                [o[0] + u[0] * a + v[0] * b, o[1] + u[1] * a + v[1] * b, o[2] + u[2] * a + v[2] * b]
            };
            for j in 0..n {
                for i in 0..n {
                    let a = id(at(i, j), &mut m);
                    let b = id(at(i + 1, j), &mut m);
                    let c = id(at(i + 1, j + 1), &mut m);
                    let d = id(at(i, j + 1), &mut m);
                    m.triangles.push([a, b, c]);
                    m.triangles.push([a, c, d]);
                }
            }
        }
        m
    }

    #[test]
    fn p3_plane_representatives_stay_on_the_plane() {
        // the quadric optimum of planar triangles lies on their plane; a cell-centre representative does not
        let m = tilted_plane(120);
        let (d, r) = cluster_decimate(&m, &ClusterParams { target_faces: 2000, ..Default::default() }).unwrap();
        assert!(d.n_faces() > 500 && d.n_faces() < 6000, "faces {}", d.n_faces());
        let worst = d.positions.iter().map(|p| (p[2] - 0.3 * p[0] - 0.2 * p[1]).abs()).fold(0.0, f64::max);
        assert!(worst < 1e-9 * r.cell_size.max(1.0), "off-plane {worst} (cell {})", r.cell_size);
        assert!(r.max_vertex_shift <= r.error_bound + 1e-12);
    }

    #[test]
    fn p3_cube_corners_kept_and_closed() {
        let m = split_cube(40);
        let (d, r) = cluster_decimate(&m, &ClusterParams { target_faces: 1500, ..Default::default() }).unwrap();
        assert!(r.faces_out < m.n_faces());
        for c in [[0., 0., 0.], [1., 1., 1.], [1., 0., 1.]] {
            let near = d.positions.iter().map(|p| dist(*p, c)).fold(f64::INFINITY, f64::min);
            assert!(near < 1e-6, "corner {c:?} lost: nearest {near}");
        }
        let s = crate::watertight::topo_summary(&d);
        assert!(s.watertight, "{s:?}");
    }

    #[test]
    fn p3_deterministic_across_thread_counts() {
        let m = split_cube(30);
        let p = ClusterParams { target_faces: 900, ..Default::default() };
        let a = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| cluster_decimate(&m, &p).unwrap().0);
        let b = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap().install(|| cluster_decimate(&m, &p).unwrap().0);
        assert_eq!(a, b);
    }

    #[test]
    fn p3_thin_sheet_cancels_instead_of_doubling() {
        // two coincident opposite-wound squares collapse to nothing, not to double faces
        let pos = vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.], [0., 0., 1e-4], [1., 0., 1e-4], [1., 1., 1e-4], [0., 1., 1e-4]];
        let t = vec![[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]];
        let m = TriMesh::new(pos, t);
        let (d, r) = cluster_decimate(&m, &ClusterParams { target_faces: 1, cell_size: Some(0.4), max_passes: 1, keep_manifold: false, input_closed: false, ..Default::default() }).unwrap();
        assert_eq!(d.n_faces(), 0, "{:?}", d.triangles);
        assert!(r.duplicate_faces >= 2);
    }

    /// Two closed cubes diagonal neighbours, their nearest edges 0.01 apart in x and y: with cells of 0.15 both edges
    /// fall into one column of cells, so plain clustering glues them into an edge with 4 faces; the repair
    /// re-clusters those cells finer until the output is closed again. (Two cubes face to face merge into one clean
    /// box instead: not a defect.)
    fn two_cubes() -> TriMesh {
        let mut m = split_cube(24);
        let b = split_cube(24);
        let off = m.positions.len() as u32;
        m.positions.extend(b.positions.iter().map(|p| [p[0] + 1.01, p[1] + 1.01, p[2]]));
        m.triangles.extend(b.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
        m
    }

    #[test]
    fn p3_manifold_repair_keeps_closed() {
        let m = two_cubes();
        assert!(crate::watertight::topo_summary(&m).watertight);
        let raw = ClusterParams { target_faces: 600, cell_size: Some(0.15), keep_manifold: false, ..Default::default() };
        let (d0, _) = cluster_decimate(&m, &raw).unwrap();
        let s0 = crate::watertight::topo_summary(&d0);
        assert!(!s0.watertight, "the stand-in must break plain clustering: {s0:?}");
        let rep_p = ClusterParams { target_faces: 600, cell_size: Some(0.15), input_closed: true, ..Default::default() };
        let (d, r) = cluster_decimate(&m, &rep_p).unwrap();
        let s = crate::watertight::topo_summary(&d);
        assert!(s.watertight, "{s:?} {r:?}");
        assert!(r.repair_rounds >= 1 && r.bad_edges_first > 0 && r.bad_edges_last == 0, "{r:?}");
        assert!(d.n_faces() < m.n_faces() / 4, "faces {}", d.n_faces());
    }

    #[test]
    fn p3_small_mesh_untouched() {
        let m = split_cube(2);
        let (d, r) = cluster_decimate(&m, &ClusterParams { target_faces: 1000, ..Default::default() }).unwrap();
        assert_eq!(d, m);
        assert_eq!(r.passes, 0);
    }

    // ---------------------------------------------------------------- FYM-P5 ----------------------------------------

    /// Icosphere with a deterministic radial displacement (closed): `amp` of the radius, hash per vertex.
    fn noisy_sphere(subdiv: u32, amp: f64, c: V3) -> TriMesh {
        let mut m = crate::primitives::icosphere(1.0, subdiv);
        for (i, p) in m.positions.iter_mut().enumerate() {
            let h = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f64 / (1u64 << 24) as f64; // [0, 1)
            let s = 1.0 + amp * (2.0 * h - 1.0);
            *p = [c[0] + p[0] * s, c[1] + p[1] * s, c[2] + p[2] * s];
        }
        m
    }

    /// Closed thin plate (box `[0,1] x [0,1] x [0,t]`) with each face split n x n: two sheets closer than a cell.
    fn thin_plate(n: usize, t: f64) -> TriMesh {
        let mut m = split_cube(n);
        for p in m.positions.iter_mut() {
            p[2] *= t;
        }
        m
    }

    /// Closed square pyramid, base [0,1]^2 at z = 0, apex (0.5, 0.5, 0.5) on a grid node for h = 1/2^k (the grid starts
    /// at the box corner): every cell around the apex that sees three of its faces has the apex as quadric optimum, so
    /// several cells get the SAME representative (one f32 vertex after the weld). Faces split n x n.
    fn pyramid(n: usize) -> TriMesh {
        let mut m = TriMesh::default();
        let mut ids = std::collections::HashMap::new();
        let mut id = |p: V3, m: &mut TriMesh| -> u32 {
            let k = [(p[0] * 1e9).round() as i64, (p[1] * 1e9).round() as i64, (p[2] * 1e9).round() as i64];
            *ids.entry(k).or_insert_with(|| {
                m.positions.push(p);
                (m.positions.len() - 1) as u32
            })
        };
        let q = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let apex = [0.5, 0.5, 0.5];
        for f in 0..4 {
            let (a, b, c) = (q[f], q[(f + 1) % 4], apex);
            let at = |i: usize, j: usize| -> V3 {
                let (u, v) = (i as f64 / n as f64, j as f64 / n as f64);
                std::array::from_fn(|k| a[k] + (b[k] - a[k]) * u + (c[k] - a[k]) * v)
            };
            for j in 0..n {
                for i in 0..n - j {
                    let (p0, p1, p2) = (id(at(i, j), &mut m), id(at(i + 1, j), &mut m), id(at(i, j + 1), &mut m));
                    m.triangles.push([p0, p1, p2]);
                    if i + j + 1 < n {
                        let p3 = id(at(i + 1, j + 1), &mut m);
                        m.triangles.push([p1, p3, p2]);
                    }
                }
            }
        }
        for j in 0..n {
            for i in 0..n {
                let at = |i: usize, j: usize| -> V3 { [i as f64 / n as f64, j as f64 / n as f64, 0.0] };
                let (a, b, c, d) = (id(at(i, j), &mut m), id(at(i, j + 1), &mut m), id(at(i + 1, j + 1), &mut m), id(at(i + 1, j), &mut m));
                m.triangles.push([a, b, c]);
                m.triangles.push([a, c, d]);
            }
        }
        m
    }

    /// Boundary loops of `m` on its position weld (union-find over the boundary edges' vertices).
    fn boundary_loops(m: &TriMesh) -> usize {
        let w = crate::watertight::position_welded(m);
        let et = crate::edges::EdgeTable::build(&w.triangles);
        let mut uf = crate::edges::Dsu::new(w.n_verts());
        let mut on = vec![false; w.n_verts()];
        for e in 0..et.len() {
            if et.incidences(e).len() == 1 {
                let (a, b) = crate::edges::unkey(et.keys[e]);
                uf.union(a, b);
                on[a as usize] = true;
                on[b as usize] = true;
            }
        }
        let mut roots: Vec<u32> = (0..w.n_verts() as u32).filter(|&v| on[v as usize]).map(|v| uf.find(v)).collect();
        roots.sort_unstable();
        roots.dedup();
        roots.len()
    }

    /// FYM-P5 (c): what the pre-pass may not raise: boundary edges, non-manifold + inconsistent edges, boundary loops.
    fn defects(m: &TriMesh) -> (usize, usize, usize) {
        let s = crate::watertight::topo_summary(m);
        (s.boundary_edges, s.nonmanifold_edges + s.inconsistent_edges, boundary_loops(m))
    }

    fn assert_no_new_defects(name: &str, m: &TriMesh, d: &TriMesh, r: &ClusterReport) {
        let (bi, ni, li) = defects(m);
        let (bo, no, lo) = defects(d);
        assert!(bo <= bi && no <= ni && lo <= li, "{name}: in (bnd {bi}, nm {ni}, loops {li}) -> out (bnd {bo}, nm {no}, loops {lo}); {r:?}");
        assert!(d.n_faces() > 0, "{name}: everything collapsed");
    }

    #[test]
    fn p5_weld_test_flags_coincident_representatives() {
        // cells 1 and 2 hold the same f32 position: the face (0, 1, 2) disappears in the position weld, so all three
        // cells are bad although the cell ids are distinct
        let c = Cells { keys: vec![0, 1, 2, 3], vcell: vec![], tris: vec![[0, 1, 2], [0, 2, 3]], collapsed: 0, duplicates: 0, split_cells: 0 };
        let reps = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0 + 1e-12, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let (bad, n) = weld_bad_cells(&c, &reps, &[0; 4]);
        assert!(bad[0] && bad[1] && bad[2], "{bad:?}");
        assert!(n >= 1);
        let reps_ok = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let (_, n_ok) = weld_bad_cells(&c, &reps_ok, &[F_BND; 4]);
        assert_eq!(n_ok, 0, "an open quad whose cells all hold input boundary vertices is not a new defect");
    }

    #[test]
    fn p5_closed_inputs_stay_closed_by_position_weld() {
        // the WATERTIGHT RULE welds by f32 position: every output must be closed there, for several cell sizes, on a
        // noisy sphere (unaligned) and on cubes whose corners sit exactly on cell planes (coincident clamped optima)
        let mut cases: Vec<(String, TriMesh, f64)> = Vec::new();
        for &h in &[0.031, 0.047, 0.07, 0.11, 0.17] {
            cases.push((format!("sphere h={h}"), noisy_sphere(5, 0.03, [0.37, -0.21, 0.13]), h));
        }
        for &h in &[0.05, 0.1, 0.125, 0.2, 0.25] {
            cases.push((format!("cube h={h}"), split_cube(40), h));
        }
        for &h in &[0.0625, 0.125, 0.25] {
            cases.push((format!("pyramid h={h}"), pyramid(32), h));
        }
        // two closed cubes whose nearest CORNERS are 0.01 apart: clustering glues them at one representative, a pinch
        // vertex (no edge has more than two faces, so the edge test alone accepts it)
        for &h in &[0.1, 0.15] {
            let mut m = split_cube(20);
            let b = split_cube(20);
            let off = m.positions.len() as u32;
            m.positions.extend(b.positions.iter().map(|p| [p[0] + 1.01, p[1] + 1.01, p[2] + 1.01]));
            m.triangles.extend(b.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
            cases.push((format!("corner-touching cubes h={h}"), m, h));
        }
        for (name, m, h) in cases {
            assert!(crate::watertight::topo_summary(&m).watertight, "{name}: input");
            let p = ClusterParams { target_faces: 1, cell_size: Some(h), input_closed: true, ..Default::default() };
            let (d, r) = cluster_decimate(&m, &p).unwrap();
            let s = crate::watertight::topo_summary(&d);
            assert!(s.watertight, "{name}: {s:?} {r:?}");
            assert_eq!(r.bad_edges_last, 0, "{name}: {r:?}");
            let mut dd = d.clone();
            assert_eq!(dd.split_pinch_vertices(), 0, "{name}: pinch vertices left {r:?}");
        }
    }

    #[test]
    fn p5_open_nonmanifold_and_layered_inputs_get_no_new_defects() {
        // (1) an open sheet; (2) two open sheets 0.01 apart, opposite normals, the second smaller (partial overlap:
        // clustering cancels the overlap and would cut a hole into the big sheet); (3) three sheets on one spine (a
        // non-manifold "book"); (4) a closed hollow shell (outer sphere + inverted inner sphere 0.01 inside)
        let plane = tilted_plane(60);
        let mut two = tilted_plane(60);
        {
            let mut b = tilted_plane(30);
            for p in b.positions.iter_mut() {
                *p = [0.3 + 0.4 * p[0], 0.3 + 0.4 * p[1], 0.3 * (0.3 + 0.4 * p[0]) + 0.2 * (0.3 + 0.4 * p[1]) + 0.01];
            }
            let off = two.positions.len() as u32;
            two.positions.extend(b.positions.iter().copied());
            two.triangles.extend(b.triangles.iter().map(|t| [t[0] + off, t[2] + off, t[1] + off]));
        }
        let book = {
            // spine on the x axis, pages at 0, 120, 240 degrees, each n x n
            let n = 40usize;
            let mut m = TriMesh::default();
            for k in 0..n + 1 {
                m.positions.push([k as f64 / n as f64, 0.0, 0.0]);
            }
            for page in 0..3 {
                let a = page as f64 * 2.0 * std::f64::consts::PI / 3.0;
                let base = m.positions.len() as u32;
                for j in 1..=n {
                    for k in 0..=n {
                        let r = j as f64 / n as f64;
                        m.positions.push([k as f64 / n as f64, r * a.cos(), r * a.sin()]);
                    }
                }
                let id = |j: usize, k: usize| -> u32 { if j == 0 { k as u32 } else { base + ((j - 1) * (n + 1) + k) as u32 } };
                for j in 0..n {
                    for k in 0..n {
                        m.triangles.push([id(j, k), id(j, k + 1), id(j + 1, k + 1)]);
                        m.triangles.push([id(j, k), id(j + 1, k + 1), id(j + 1, k)]);
                    }
                }
            }
            m
        };
        let shell = {
            let mut m = noisy_sphere(5, 0.0, [0.0; 3]);
            let inner = noisy_sphere(5, 0.0, [0.0; 3]);
            let off = m.positions.len() as u32;
            m.positions.extend(inner.positions.iter().map(|p| [p[0] * 0.99, p[1] * 0.99, p[2] * 0.99]));
            m.triangles.extend(inner.triangles.iter().map(|t| [t[0] + off, t[2] + off, t[1] + off]));
            m
        };
        // FYM-P5v: an open input with zero non-manifold edges (`two_cubes` minus one far-corner triangle: bnd 3, nm 0,
        // loops 1) must still repair newly glued interior 4-face non-manifold edges (`no == 0`), killing M4 ("open
        // inputs allow any defect").
        let open_two_cubes = {
            let mut m = two_cubes();
            let drop_idx = m
                .triangles
                .iter()
                .position(|t| t.iter().all(|&v| m.positions[v as usize].iter().all(|&c| c < 0.2)))
                .unwrap();
            m.triangles.remove(drop_idx);
            m
        };
        for (name, m, h, closed) in [
            ("plane", plane, 0.07, false),
            ("two sheets", two, 0.07, false),
            ("book", book, 0.09, false),
            ("open two cubes", open_two_cubes, 0.15, false),
            ("hollow shell", shell, 0.06, true),
        ] {
            let p = ClusterParams { target_faces: 1, cell_size: Some(h), input_closed: closed, ..Default::default() };
            let (d, r) = cluster_decimate(&m, &p).unwrap();
            assert!(d.n_faces() < m.n_faces(), "{name}: no reduction {r:?}");
            assert_no_new_defects(name, &m, &d, &r);
        }
    }

    #[test]
    fn p5_crease_split_keeps_a_thin_plate() {
        // a 0.02 thick plate with cells of 0.08: one representative per cell puts the top and the bottom sheet into
        // the same cells (they cancel or need the repair to unclustering); the crease split keeps one representative
        // per sheet, so the plate keeps its thickness and the face count stays near the cell budget
        let m = thin_plate(48, 0.02);
        let p0 = ClusterParams { target_faces: 1, cell_size: Some(0.08), input_closed: true, ..Default::default() };
        let p1 = ClusterParams { crease_deg: Some(60.0), ..p0.clone() };
        let (d0, r0) = cluster_decimate(&m, &p0).unwrap();
        let (d1, r1) = cluster_decimate(&m, &p1).unwrap();
        assert!(crate::watertight::topo_summary(&d1).watertight, "{r1:?}");
        assert!(r1.split_cells > 0, "{r1:?}");
        assert!(d1.n_faces() > 0, "{r1:?}");
        let e1 = crate::metrics::dense_distance(&m, &d1, 20000).hausdorff;
        assert!(e1 < 0.08, "split: Hausdorff {e1} above one cell");
        if d0.n_faces() > 0 {
            let e0 = crate::metrics::dense_distance(&m, &d0, 20000).hausdorff;
            // better on at least one of (error, size) and not worse on the other
            let better = (e1 < 0.8 * e0 && d1.n_faces() <= d0.n_faces() * 5 / 4) || (d1.n_faces() * 2 < d0.n_faces() && e1 <= 1.25 * e0);
            assert!(better, "split: {e1:.4} / {} faces; one rep: {e0:.4} / {} faces", d1.n_faces(), d0.n_faces());
        }
        assert!(r1.unclustered_vertices <= r0.unclustered_vertices, "{r1:?} vs {r0:?}");
    }

    #[test]
    fn p5_clamp_box_lets_an_optimum_just_outside_the_cell_stand() {
        // planes x = 1.05, y = 0.5, z = 0.5 meet at (1.05, 0.5, 0.5), 0.05 outside the cell [0, 1]^3: the cell box
        // clamps it to x = 1, a box grown to 1.5 cells keeps it
        let mut a = Acc { q: [0.0; 10], s: [0.5, 0.5, 0.5], n: 1 };
        for (n, d) in [([1.0, 0.0, 0.0], -1.05), ([0.0, 1.0, 0.0], -0.5), ([0.0, 0.0, 1.0], -0.5)] {
            let pq = [n[0] * n[0], n[0] * n[1], n[0] * n[2], n[0] * d, n[1] * n[1], n[1] * n[2], n[1] * d, n[2] * n[2], n[2] * d, d * d];
            for (qi, pi) in a.q.iter_mut().zip(pq) {
                *qi += pi;
            }
        }
        let tight = representative(&a, [0.0; 3], 1.0, 1.0);
        let grown = representative(&a, [0.0; 3], 1.0, 1.5);
        assert!((tight[0] - 1.0).abs() < 1e-12, "{tight:?}");
        assert!(dist(grown, [1.05, 0.5, 0.5]) < 1e-9, "{grown:?}");
    }

    #[test]
    fn p5_crease_split_is_deterministic_across_thread_counts() {
        let m = noisy_sphere(5, 0.02, [0.1, 0.2, 0.3]);
        let p = ClusterParams { target_faces: 3000, crease_deg: Some(45.0), ..Default::default() };
        let a = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| cluster_decimate(&m, &p).unwrap().0);
        let b = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap().install(|| cluster_decimate(&m, &p).unwrap().0);
        assert_eq!(a, b);
    }

    /// Closed hex-face frustum / blade prism built from 8 corners `c[0..8]` (cube corner order: `x` slow or `[x,y,z]`
    /// matching `split_cube`), each face subdivided `n x n` with exact bit-welded vertices.
    fn split_hex(corners: [V3; 8], n: usize) -> TriMesh {
        // corners index: bit0 = x, bit1 = y, bit2 = z
        let quad_faces: [[usize; 4]; 6] = [
            [0, 2, 3, 1], // z = 0 (outward -z)
            [4, 5, 7, 6], // z = 1 (outward +z)
            [0, 1, 5, 4], // y = 0 (outward -y)
            [2, 6, 7, 3], // y = 1 (outward +y)
            [0, 4, 6, 2], // x = 0 (outward -x)
            [1, 3, 7, 5], // x = 1 (outward +x)
        ];
        let mut m = TriMesh::default();
        let mut map = std::collections::HashMap::new();
        for q in quad_faces {
            let (p00, p10, p11, p01) = (corners[q[0]], corners[q[1]], corners[q[2]], corners[q[3]]);
            let mut id = |p: V3, m: &mut TriMesh| -> u32 {
                let k = [(p[0] * 1e12).round() as i64, (p[1] * 1e12).round() as i64, (p[2] * 1e12).round() as i64];
                *map.entry(k).or_insert_with(|| {
                    m.positions.push(p);
                    (m.positions.len() - 1) as u32
                })
            };
            let at = |i: usize, j: usize| -> V3 {
                let (u, v) = (i as f64 / n as f64, j as f64 / n as f64);
                std::array::from_fn(|k| {
                    (1.0 - u) * (1.0 - v) * p00[k] + u * (1.0 - v) * p10[k] + u * v * p11[k] + (1.0 - u) * v * p01[k]
                })
            };
            for j in 0..n {
                for i in 0..n {
                    let (a, b, c, d) = (id(at(i, j), &mut m), id(at(i + 1, j), &mut m), id(at(i + 1, j + 1), &mut m), id(at(i, j + 1), &mut m));
                    m.triangles.push([a, b, c]);
                    m.triangles.push([a, c, d]);
                }
            }
        }
        m
    }

    #[test]
    fn p5v_weld_check_repairs_coincident_cell_representatives() {
        // Two mirror-symmetric closed V-ridge frustums across the grid plane x = 0.80 (`cell_size = 0.40`, `lo = [0,0,0]`
        // anchored by a tiny closed cube in `[0, 0.02]^3`): the left frustum has a 3 x 4 cell base at x = 0.05 (`ix = 0`)
        // and a narrow ridge at x = 0.79 (`ix = 1`, `y in [0.58, 0.62]`, `z in [0.45, 1.15]`) whose sloped walls meet past
        // x = 0.80, so cells `(1, 1, 0..3)` clamp their quadric optima to `x = 0.80`; the right mirror (`x' = 1.60 - x`,
        // base in `ix = 3`, ridge in `ix = 2`) clamps cells `(2, 1, 0..3)` to the IDENTICAL `[0.80, y_c, z_c]` points.
        // By cell id both reduced frustums are closed and disjoint (`bad_edges_first == 0`, 0 pinch vertices), yet
        // welding f32 positions glues their ridges into 3 non-manifold 4-face edges unless `weld_check` refines them.
        let mut m = split_cube(2);
        for p in &mut m.positions {
            *p = [p[0] * 0.02, p[1] * 0.02, p[2] * 0.02];
        }
        let left_corners: [V3; 8] = [
            [0.05, 0.05, 0.05],
            [0.79, 0.58, 0.45],
            [0.05, 1.15, 0.05],
            [0.79, 0.62, 0.45],
            [0.05, 0.05, 1.55],
            [0.79, 0.58, 1.15],
            [0.05, 1.15, 1.55],
            [0.79, 0.62, 1.15],
        ];
        let left = split_hex(left_corners, 24);
        let off_l = m.positions.len() as u32;
        m.positions.extend_from_slice(&left.positions);
        m.triangles.extend(left.triangles.iter().map(|t| [t[0] + off_l, t[1] + off_l, t[2] + off_l]));

        let off_r = m.positions.len() as u32;
        m.positions.extend(left.positions.iter().map(|p| [1.60 - p[0], p[1], p[2]]));
        m.triangles.extend(left.triangles.iter().map(|t| [t[0] + off_r, t[2] + off_r, t[1] + off_r]));

        assert!(crate::watertight::topo_summary(&m).watertight, "fixture must be watertight on input");
        let p_no_weld = ClusterParams {
            target_faces: 1,
            cell_size: Some(0.4),
            input_closed: true,
            weld_check: false,
            ..Default::default()
        };
        let (d_no, r_no) = cluster_decimate(&m, &p_no_weld).unwrap();
        let s_no = crate::watertight::topo_summary(&d_no);
        assert_eq!(r_no.bad_edges_first, 0, "cell-id topology alone is already clean: {r_no:?}");
        assert!(!s_no.watertight && s_no.nonmanifold_edges >= 1, "without weld_check the glued ridge must break watertight: {s_no:?}");

        let p_weld = ClusterParams { weld_check: true, ..p_no_weld };
        let (d_ok, r_ok) = cluster_decimate(&m, &p_weld).unwrap();
        let s_ok = crate::watertight::topo_summary(&d_ok);
        assert!(r_ok.weld_bad_first >= 1 && r_ok.weld_rounds >= 1, "weld_check must fire: {r_ok:?}");
        assert!(s_ok.watertight, "weld_check must restore watertightness: {s_ok:?} {r_ok:?}");
    }

    #[test]
    fn p5v_elongated_extent_clamps_min_cell_without_axis_overflow() {
        // An elongated closed bar `[0, 1000] x [0, 1] x [0, 1]` with a tiny requested cell_size: `min_h` (~0.122) must
        // derive from the LONGEST bbox extent (1000), not the shortest (1), or `grid_key` saturates `AXIS_MAX` along x
        // at x ~ 128 and collapses 87 % of the bar onto one plane.
        let mut m = split_cube(16);
        for p in &mut m.positions {
            *p = [p[0] * 1000.0, p[1], p[2]];
        }
        let (d, _) = cluster_decimate(
            &m,
            &ClusterParams { target_faces: 1, cell_size: Some(1e-5), input_closed: true, ..Default::default() },
        )
        .unwrap();
        let (lo, hi) = d.bbox();
        assert!((lo[0] - 0.0).abs() < 1.0 && (hi[0] - 1000.0).abs() < 1.0, "x span collapsed: {lo:?}..{hi:?}");
        assert!(crate::watertight::topo_summary(&d).watertight);
    }

    #[test]
    fn p5v_scale_and_origin_offset_invariance() {
        // Same closed displaced mesh at radius 0.02 (metres), scaled x1000 (millimetres), and shifted +10,000 units
        // (where world-space f32 ULP is ~0.00098, larger than fine triangle edges): all three must produce the same
        // reduced mesh up to similarity transform and stay closed.
        let mut base = noisy_sphere(5, 0.03, [0.0; 3]);
        for p in &mut base.positions {
            *p = [p[0] * 0.02, p[1] * 0.02, p[2] * 0.02];
        }
        let mm = TriMesh::new(base.positions.iter().map(|p| [p[0] * 1000.0, p[1] * 1000.0, p[2] * 1000.0]).collect(), base.triangles.clone());
        let off = TriMesh::new(base.positions.iter().map(|p| [p[0] + 10_000.0, p[1] + 10_000.0, p[2] + 10_000.0]).collect(), base.triangles.clone());

        let p = ClusterParams { target_faces: 2000, input_closed: true, crease_deg: Some(30.0), clamp_cells: 1.5, ..Default::default() };
        let (d_base, r_base) = cluster_decimate(&base, &p).unwrap();
        let (d_mm, r_mm) = cluster_decimate(&mm, &p).unwrap();
        let (d_off, r_off) = cluster_decimate(&off, &p).unwrap();

        assert_eq!(r_mm.faces_out, r_base.faces_out);
        assert_eq!(r_off.faces_out, r_base.faces_out, "offset changed faces_out: {r_off:?} vs {r_base:?}");
        assert_eq!(r_off.split_cells, r_base.split_cells, "offset crushed crease splits: {r_off:?} vs {r_base:?}");
        assert_eq!(r_off.unclustered_vertices, r_base.unclustered_vertices);

        let d_mm_back = TriMesh::new(d_mm.positions.iter().map(|q| [q[0] / 1000.0, q[1] / 1000.0, q[2] / 1000.0]).collect(), d_mm.triangles.clone());
        let d_off_back = TriMesh::new(d_off.positions.iter().map(|q| [q[0] - 10_000.0, q[1] - 10_000.0, q[2] - 10_000.0]).collect(), d_off.triangles.clone());
        assert!(crate::watertight::topo_summary(&d_mm_back).watertight);
        assert!(crate::watertight::topo_summary(&d_off_back).watertight);
        let diag = base.bbox_diag();
        let e_mm = crate::metrics::dense_distance(&d_base, &d_mm_back, 10_000).hausdorff / diag;
        let e_off = crate::metrics::dense_distance(&d_base, &d_off_back, 10_000).hausdorff / diag;
        assert!(e_mm < 1e-9, "mm drift {e_mm}");
        assert!(e_off < 1e-9, "offset +10,000 drift {e_off}");
    }

    /// A triangle index past the vertex list is a clean `Err(Invalid)`, not an index panic (public entry point).
    #[test]
    fn out_of_range_triangle_index_is_an_error_not_a_panic() {
        let pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let m = TriMesh::new(pos, vec![[0, 1, 2], [0, 1, 7]]);
        for cell_size in [None, Some(0.5)] {
            let p = ClusterParams { target_faces: 1, cell_size, ..Default::default() };
            let r = std::panic::catch_unwind(|| cluster_decimate(&m, &p));
            let r = r.expect("cluster_decimate must not panic on a bad triangle index");
            match r {
                Err(crate::Error::Invalid(msg)) => assert!(msg.contains("out of range"), "{msg}"),
                other => panic!("expected Invalid, got ok={}", other.is_ok()),
            }
        }
    }
}
