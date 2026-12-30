//! L4a surface extraction: naive surface nets (one vertex per surface sheet per cell, one quad per sign-changing
//! node edge) made manifold by splitting the cell vertex where a cell holds several sheets.
//!
//! **Sheets of a cell.** The sign-changing edges of a cell are linked through its six faces: a face with two
//! sign-changing edges links them; a face with four (a checkerboard: two inside corners on one diagonal, two outside
//! on the other) links the two edges at each OUTSIDE corner, i.e. the two inside corners are joined across the face
//! (inside is 18-connected, outside 6-connected: the exterior flood in `sdf.rs` uses 6-neighbours, so the two rules
//! agree). Every sign-changing edge lies on exactly two faces, so the links form disjoint cycles (marching cubes'
//! polygons with a consistent face rule); each cycle becomes one output vertex. A quad (one per sign-changing node
//! edge, its four cells' vertices) then shares each of its edges with exactly one other quad and every vertex fan
//! is one disk, except in one configuration: a checkerboard face whose two links belong to ONE cycle in BOTH cells
//! that share the face (a sub-cell tunnel). That would join two quads twice; it is removed before extraction by
//! making the face's lowest outside corner inside (`conflict_fills` in the report), then the flood re-runs.

use super::sdf::{SignGrid, BRICK, UNIFORM_IN, UNIFORM_OUT};
use crate::math::*;
use rayon::prelude::*;
use std::sync::OnceLock;

/// Cell corner c (bit 0 = +x, bit 1 = +y, bit 2 = +z).
#[inline]
fn corner_off(c: usize) -> [usize; 3] {
    [c & 1, (c >> 1) & 1, (c >> 2) & 1]
}

/// The 12 cell edges: (corner, corner, axis); the first corner is the low one.
const EDGES: [(usize, usize, usize); 12] = [
    (0, 1, 0),
    (2, 3, 0),
    (4, 5, 0),
    (6, 7, 0),
    (0, 2, 1),
    (1, 3, 1),
    (4, 6, 1),
    (5, 7, 1),
    (0, 4, 2),
    (1, 5, 2),
    (2, 6, 2),
    (3, 7, 2),
];

/// Faces: (axis, side), corners in cyclic order. Face index = 2 * axis + side.
const FACES: [[usize; 4]; 6] = [[0, 2, 6, 4], [1, 3, 7, 5], [0, 1, 5, 4], [2, 3, 7, 6], [0, 1, 3, 2], [4, 5, 7, 6]];

fn edge_id(c0: usize, c1: usize) -> usize {
    let (a, b) = (c0.min(c1), c0.max(c1));
    EDGES.iter().position(|e| e.0 == a && e.1 == b).expect("cell edge")
}

/// Per corner mask: the cycles of sign-changing edges.
pub(crate) struct MaskTable {
    /// cycle index of each edge (255: no sign change)
    pub cycle_of: [[u8; 12]; 256],
    pub ncycles: [u8; 256],
    /// per mask, per cycle: bit f set when the cycle holds both links of checkerboard face f
    pub double: [[u8; 4]; 256],
}

pub(crate) fn table() -> &'static MaskTable {
    static T: OnceLock<MaskTable> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = MaskTable { cycle_of: [[255; 12]; 256], ncycles: [0; 256], double: [[0; 4]; 256] };
        for mask in 0..256usize {
            let ins = |c: usize| mask >> c & 1 == 1;
            let chg: Vec<bool> = EDGES.iter().map(|e| ins(e.0) != ins(e.1)).collect();
            // links: per edge up to two partners (one per face), plus the face of each link
            let mut links: Vec<Vec<(usize, usize)>> = vec![Vec::new(); 12];
            let mut face_links: Vec<Vec<(usize, usize)>> = vec![Vec::new(); 6];
            for (f, fc) in FACES.iter().enumerate() {
                let fe: Vec<usize> = (0..4).map(|i| edge_id(fc[i], fc[(i + 1) % 4])).collect();
                let ce: Vec<usize> = fe.iter().copied().filter(|&e| chg[e]).collect();
                let pairs: Vec<(usize, usize)> = match ce.len() {
                    0 => vec![],
                    2 => vec![(ce[0], ce[1])],
                    4 => {
                        // link the two edges at each outside corner
                        let mut p = Vec::new();
                        for i in 0..4 {
                            if !ins(fc[i]) {
                                p.push((fe[(i + 3) % 4], fe[i]));
                            }
                        }
                        p
                    }
                    _ => unreachable!("a face has an even number of sign changes"),
                };
                for &(a, b) in &pairs {
                    links[a].push((b, f));
                    links[b].push((a, f));
                    face_links[f].push((a, b));
                }
            }
            let mut cyc = [255u8; 12];
            let mut nc = 0u8;
            for e0 in 0..12 {
                if !chg[e0] || cyc[e0] != 255 {
                    continue;
                }
                let mut stack = vec![e0];
                cyc[e0] = nc;
                while let Some(e) = stack.pop() {
                    for &(o, _) in &links[e] {
                        if cyc[o] == 255 {
                            cyc[o] = nc;
                            stack.push(o);
                        }
                    }
                }
                nc += 1;
            }
            assert!(nc <= 4, "at most 4 sheets per cell");
            let mut dbl = [0u8; 4];
            for (f, fl) in face_links.iter().enumerate() {
                if fl.len() == 2 && cyc[fl[0].0] == cyc[fl[1].0] {
                    dbl[cyc[fl[0].0] as usize] |= 1 << f;
                }
            }
            t.cycle_of[mask] = cyc;
            t.ncycles[mask] = nc;
            t.double[mask] = dbl;
        }
        t
    })
}

#[inline]
fn cell_mask(sg: &SignGrid, c: [usize; 3]) -> u8 {
    let mut m = 0u8;
    for k in 0..8 {
        let o = corner_off(k);
        if sg.inside(c[0] + o[0], c[1] + o[1], c[2] + o[2]) {
            m |= 1 << k;
        }
    }
    m
}

/// How many separate pieces the surface of `cells` has: the components of their inside corners under the
/// extraction's connectivity (inside is 18-connected: cell edges and face diagonals).
pub fn pieces(sg: &SignGrid, cells: &[(u64, u8)]) -> usize {
    let g = &sg.g;
    let corner_id = |id: u64, c: usize| {
        let p = g.node_ijk(id);
        let o = corner_off(c);
        g.node_id(p[0] + o[0], p[1] + o[1], p[2] + o[2])
    };
    let mut ids: Vec<u64> =
        cells.iter().flat_map(|&(id, m)| (0..8).filter(move |&c| m >> c & 1 == 1).map(move |c| corner_id(id, c))).collect();
    ids.sort_unstable();
    ids.dedup();
    let mut parent: Vec<usize> = (0..ids.len()).collect();
    fn root(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let mut n = ids.len();
    for &(id, m) in cells {
        let ins: Vec<usize> = (0..8).filter(|&c| m >> c & 1 == 1).collect();
        for (i, &a) in ins.iter().enumerate() {
            for &b in &ins[i + 1..] {
                if (a ^ b).count_ones() > 2 {
                    continue;
                }
                let (Ok(x), Ok(y)) = (ids.binary_search(&corner_id(id, a)), ids.binary_search(&corner_id(id, b))) else {
                    continue;
                };
                let (x, y) = (root(&mut parent, x), root(&mut parent, y));
                if x != y {
                    parent[x] = y;
                    n -= 1;
                }
            }
        }
    }
    n
}

/// The cells (min-corner node id, mask) the surface passes, sorted by id.
pub fn surface_cells(sg: &SignGrid) -> Vec<(u64, u8)> {
    let g = &sg.g;
    let nbt = g.bricks();
    let mut cells: Vec<(u64, u8)> = (0..nbt)
        .into_par_iter()
        // FYM-T43: unindexed collect: rayon documents no order here (its implementation keeps the source order);
        // pinned by tests/t43_voxel_determinism.rs (1 vs 8 threads, byte-equal). Do not rely on it for new sites.
        .flat_map_iter(|b| {
            let bi = g.brick_ijk(b);
            let me = sg.table[b];
            let uniform = me == UNIFORM_IN || me == UNIFORM_OUT;
            // a uniform brick only needs the cells that reach into a differing +x/+y/+z neighbour
            let mut border_only = false;
            if uniform {
                let mut differs = false;
                for d in 1..8usize {
                    let o = corner_off(d);
                    let nbi = [bi[0] + o[0], bi[1] + o[1], bi[2] + o[2]];
                    if (0..3).any(|k| nbi[k] >= g.nb[k]) {
                        continue;
                    }
                    if sg.table[g.brick_index(nbi)] != me {
                        differs = true;
                        break;
                    }
                }
                if !differs {
                    return Vec::new();
                }
                border_only = true;
            }
            let mut out = Vec::new();
            for lz in 0..BRICK {
                for ly in 0..BRICK {
                    for lx in 0..BRICK {
                        if border_only && lx != BRICK - 1 && ly != BRICK - 1 && lz != BRICK - 1 {
                            continue;
                        }
                        let c = [bi[0] * BRICK + lx, bi[1] * BRICK + ly, bi[2] * BRICK + lz];
                        if (0..3).any(|k| c[k] + 1 >= g.n[k]) {
                            continue;
                        }
                        let m = cell_mask(sg, c);
                        if m != 0 && m != 255 {
                            out.push((g.node_id(c[0], c[1], c[2]), m));
                        }
                    }
                }
            }
            out
        })
        .collect();
    cells.par_sort_unstable_by_key(|x| x.0);
    cells
}

/// Checkerboard faces whose two links lie on one cycle in both cells that share them. Returns the node to fill
/// for each (the face's lowest-id outside corner), sorted, deduplicated.
pub fn conflict_nodes(sg: &SignGrid, cells: &[(u64, u8)]) -> Vec<u64> {
    let t = table();
    let g = &sg.g;
    let find = |id: u64| cells.binary_search_by_key(&id, |x| x.0).ok().map(|i| cells[i].1);
    let mut out: Vec<u64> = cells
        .par_iter()
        // FYM-T43: unindexed collect: rayon documents no order here (its implementation keeps the source order);
        // pinned by tests/t43_voxel_determinism.rs (1 vs 8 threads, byte-equal). Do not rely on it for new sites.
        .flat_map_iter(|&(id, m)| {
            let mut v = Vec::new();
            let c = g.node_ijk(id);
            for cy in 0..t.ncycles[m as usize] as usize {
                let d = t.double[m as usize][cy];
                // only the + side faces (each shared face is checked once, from its lower cell)
                for axis in 0..3 {
                    let f = 2 * axis + 1;
                    if d >> f & 1 == 0 {
                        continue;
                    }
                    let mut nc = c;
                    nc[axis] += 1;
                    if nc[axis] + 1 >= g.n[axis] {
                        continue;
                    }
                    let Some(m2) = find(g.node_id(nc[0], nc[1], nc[2])) else { continue };
                    let f2 = 2 * axis;
                    let both = (0..t.ncycles[m2 as usize] as usize).any(|c2| t.double[m2 as usize][c2] >> f2 & 1 == 1);
                    if both {
                        let mut best = u64::MAX;
                        for &k in &FACES[f] {
                            if m >> k & 1 == 0 {
                                let o = corner_off(k);
                                best = best.min(g.node_id(c[0] + o[0], c[1] + o[1], c[2] + o[2]));
                            }
                        }
                        v.push(best);
                    }
                }
            }
            v
        })
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Per cell: vertex positions, their cell, crossing counts per vertex, the crossings (for the QEF).
type CellVerts = (Vec<V3>, Vec<[u32; 3]>, Vec<u32>, Vec<V3>);

/// Surface-nets mesh in grid space.
pub struct Nets {
    pub positions: Vec<V3>,
    pub triangles: Vec<[u32; 3]>,
    /// cells holding more than one vertex (split sheets)
    pub split_cells: usize,
    /// per vertex: its cell's min corner (grid space) and the crossing points of its edges (for the QEF)
    pub vertex_cell: Vec<[u32; 3]>,
    pub crossings_off: Vec<u32>,
    pub crossings: Vec<V3>,
}

/// Every corner node of the surface cells (sorted, unique): where the band distance is needed.
pub fn band_nodes(sg: &SignGrid, cells: &[(u64, u8)]) -> Vec<u64> {
    let g = &sg.g;
    let mut v: Vec<u64> = cells
        .par_iter()
        // FYM-T43: unindexed collect: rayon documents no order here (its implementation keeps the source order);
        // pinned by tests/t43_voxel_determinism.rs (1 vs 8 threads, byte-equal). Do not rely on it for new sites.
        .flat_map_iter(|&(id, _)| {
            let c = g.node_ijk(id);
            (0..8).map(move |k| {
                let o = corner_off(k);
                g.node_id(c[0] + o[0], c[1] + o[1], c[2] + o[2])
            })
        })
        .collect();
    v.par_sort_unstable();
    v.dedup();
    v
}

/// Build the surface-nets mesh. `dist(node id)` = unsigned distance (grid units) at a band node.
pub fn extract(sg: &SignGrid, cells: &[(u64, u8)], nodes: &[u64], dist: &[f32], keep_crossings: bool) -> crate::Result<Nets> {
    let t = table();
    let g = &sg.g;
    let d_at = |id: u64| -> f64 {
        match nodes.binary_search(&id) {
            Ok(i) => dist[i] as f64,
            Err(_) => 0.0,
        }
    };
    // first vertex of each cell
    let mut first = Vec::with_capacity(cells.len() + 1);
    let mut acc = 0u32;
    let mut split_cells = 0;
    for &(_, m) in cells {
        first.push(acc);
        let n = t.ncycles[m as usize] as u32;
        if n > 1 {
            split_cells += 1;
        }
        acc += n;
    }
    first.push(acc);
    // vertices: mean of the edge crossings of each cycle
    let per_cell: Vec<CellVerts> = cells
        .par_iter()
        .map(|&(id, m)| {
            let c = g.node_ijk(id);
            let nc = t.ncycles[m as usize] as usize;
            let mut sum = vec![[0.0f64; 3]; nc];
            let mut cnt = vec![0usize; nc];
            let mut pts: Vec<Vec<V3>> = vec![Vec::new(); nc];
            for (e, &(c0, c1, _)) in EDGES.iter().enumerate() {
                let cy = t.cycle_of[m as usize][e];
                if cy == 255 {
                    continue;
                }
                let (o0, o1) = (corner_off(c0), corner_off(c1));
                let p0 = [c[0] + o0[0], c[1] + o0[1], c[2] + o0[2]];
                let p1 = [c[0] + o1[0], c[1] + o1[1], c[2] + o1[2]];
                let (d0, d1) = (d_at(g.node_id(p0[0], p0[1], p0[2])), d_at(g.node_id(p1[0], p1[1], p1[2])));
                let w = if d0 + d1 > 0.0 { d0 / (d0 + d1) } else { 0.5 };
                let q = [0, 1, 2].map(|k| p0[k] as f64 + w * (p1[k] as f64 - p0[k] as f64));
                let cy = cy as usize;
                sum[cy] = add(sum[cy], q);
                cnt[cy] += 1;
                if keep_crossings {
                    pts[cy].push(q);
                }
            }
            let pos: Vec<V3> = (0..nc).map(|i| scale(sum[i], 1.0 / cnt[i] as f64)).collect();
            let cellv = vec![[c[0] as u32, c[1] as u32, c[2] as u32]; nc];
            let mut off = Vec::with_capacity(nc);
            let mut flat = Vec::new();
            for p in pts {
                off.push(p.len() as u32);
                flat.extend(p);
            }
            (pos, cellv, off, flat)
        })
        .collect();
    let mut positions = Vec::with_capacity(acc as usize);
    let mut vertex_cell = Vec::with_capacity(acc as usize);
    let mut crossings_off = vec![0u32];
    let mut crossings = Vec::new();
    for (p, cv, off, flat) in per_cell {
        positions.extend(p);
        vertex_cell.extend(cv);
        if keep_crossings {
            for o in off {
                let last = *crossings_off.last().unwrap_or(&0);
                crossings_off.push(last + o);
            }
            crossings.extend(flat);
        }
    }
    // quads: one per sign-changing node edge, emitted by the cell whose corner 0 is the edge's low node
    let lookup = |id: u64| -> Option<usize> { cells.binary_search_by_key(&id, |x| x.0).ok() };
    let missing = std::sync::atomic::AtomicBool::new(false);
    let triangles: Vec<[u32; 3]> = cells
        .par_iter()
        // FYM-T43: unindexed collect: rayon documents no order here (its implementation keeps the source order);
        // pinned by tests/t43_voxel_determinism.rs (1 vs 8 threads, byte-equal). Do not rely on it for new sites.
        .flat_map_iter(|&(id, m)| {
            let c = g.node_ijk(id);
            let mut out = Vec::new();
            for a in 0..3 {
                let (c0, c1) = (0usize, 1usize << a);
                let (i0, i1) = (m >> c0 & 1 == 1, m >> c1 & 1 == 1);
                if i0 == i1 {
                    continue;
                }
                let (u, v) = ((a + 1) % 3, (a + 2) % 3);
                let mut q = [0u32; 4];
                if c[u] == 0 || c[v] == 0 {
                    missing.store(true, std::sync::atomic::Ordering::Relaxed);
                    return out;
                }
                for (s, (du, dv)) in [(0usize, 0usize), (1, 0), (1, 1), (0, 1)].into_iter().enumerate() {
                    let mut cc = c;
                    cc[u] -= du;
                    cc[v] -= dv;
                    let Some(ci) = lookup(g.node_id(cc[0], cc[1], cc[2])) else {
                        missing.store(true, std::sync::atomic::Ordering::Relaxed);
                        return out;
                    };
                    let mm = cells[ci].1;
                    let corner = (du << u) | (dv << v);
                    let e = edge_id(corner, corner | (1 << a));
                    let cy = t.cycle_of[mm as usize][e];
                    debug_assert!(cy != 255);
                    q[s] = first[ci] + cy as u32;
                }
                if !i0 {
                    q.reverse(); // the low node is outside: the normal points -axis
                }
                let p = |i: usize| positions[q[i] as usize];
                if dist2(p(0), p(2)) <= dist2(p(1), p(3)) {
                    out.push([q[0], q[1], q[2]]);
                    out.push([q[0], q[2], q[3]]);
                } else {
                    out.push([q[1], q[2], q[3]]);
                    out.push([q[1], q[3], q[0]]);
                }
            }
            out
        })
        .collect();
    if missing.into_inner() {
        return Err(crate::Error::Topology("voxel remesh: internal error, a sign-changing node edge has no surface cell".into()));
    }
    Ok(Nets { positions, triangles, split_cells, vertex_cell, crossings_off, crossings })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_table_is_marching_cubes_like() {
        let t = table();
        assert_eq!(t.ncycles[0], 0);
        assert_eq!(t.ncycles[255], 0);
        // one corner in: one triangle sheet
        assert_eq!(t.ncycles[1], 1);
        // two opposite corners in (corner-only contact): two sheets
        assert_eq!(t.ncycles[1 | 128], 2);
        // two face-diagonal corners in: joined across the face (one sheet)
        assert_eq!(t.ncycles[1 | 8], 1);
        // two face-diagonal corners OUT (6 in): the outside corners are cut off separately
        assert_eq!(t.ncycles[255 ^ (1 | 8)], 2);
        // every mask: each sign-changing edge on exactly one cycle, complements have the same edge sets
        for m in 0..256 {
            for e in 0..12 {
                assert_eq!(t.cycle_of[m][e] == 255, t.cycle_of[255 - m][e] == 255);
            }
        }
    }
}
