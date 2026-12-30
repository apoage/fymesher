//! S5 (route A): integer edge offsets of the position field and their repair by a min-cost flow.
//!
//! Every mesh edge (a, b) gets the rotation r (rot90(q_b, r) ~ q_a) and the integer lattice offset D (in a's frame)
//! between the lattice points nearest a and b (`posfield::compat_index`). A regular triangle is consistent when its
//! three offsets, rotated into one frame, sum to zero. The rounded offsets leave a few triangles with a non-zero sum
//! (a "charge"). As in QuadriFlow (Huang, Zhou, Niessner, Guibas, SGP 2018; PAPERS #4) the charges are removed by a
//! min-cost flow over the dual graph: a unit change of one edge offset moves a unit of charge from one face to the other
//! (rotated by the faces' frames), at the cost of the change's distance from the continuous offset. Here the flow is
//! solved by successive shortest paths (Dijkstra per unit of charge, 4 rotation states per face); a path ends at a face
//! whose own charge it cancels, at a singular face (its frames do not close: it absorbs charge) or at a boundary edge.
//! Written for fymesher from the paper.

use super::posfield::{compat_index2, match_rot, rot90, PosField};
use crate::math::*;
use crate::mesh::TriMesh;
use serde::Serialize;
use std::collections::{BinaryHeap, HashMap};

pub type I2 = [i64; 2];

/// R90^k applied to an integer 2-vector ((x, y) -> (-y, x) per step).
#[inline]
pub fn r90(v: I2, k: u8) -> I2 {
    match k & 3 {
        0 => v,
        1 => [-v[1], v[0]],
        2 => [-v[0], -v[1]],
        _ => [v[1], -v[0]],
    }
}
#[inline]
fn r90f(v: [f64; 2], k: u8) -> [f64; 2] {
    match k & 3 {
        0 => v,
        1 => [-v[1], v[0]],
        2 => [-v[0], -v[1]],
        _ => [v[1], -v[0]],
    }
}

/// Offsets on the mesh's edges.
#[derive(Clone, Debug, Default)]
pub struct Offsets {
    /// Undirected edges (a < b).
    pub edges: Vec<(u32, u32)>,
    pub index: HashMap<(u32, u32), u32>,
    /// rot90(q_b, r) ~ q_a.
    pub rot: Vec<u8>,
    /// Integer offset (a's frame).
    pub d: Vec<I2>,
    /// Continuous offset (a's frame), for the costs.
    pub dc: Vec<[f64; 2]>,
    /// Per face: its 3 edges and the rotation that maps each edge's stored offset into the face's frame (vertex 0's).
    pub face_edges: Vec<[(u32, u8); 3]>,
    pub singular: Vec<bool>,
    /// Edge -> faces (1 or 2).
    pub edge_faces: Vec<[u32; 2]>,
    /// Edges whose rounded offset spanned more than one cell before the clamp.
    pub long_before_clamp: usize,
    /// FYM-G1q: per edge, bit k set = component k of `d` is pinned (the repair never changes it). Empty = no pins.
    pub locked: Vec<u8>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct OffsetStats {
    pub edges: usize,
    pub long_before_clamp: usize,
    pub zero_edges: usize,
    pub unit_edges: usize,
    pub diagonal_edges: usize,
    pub long_edges: usize,
    pub singular_faces: usize,
    pub charged_faces_before: usize,
    pub charge_before: i64,
    pub charged_faces_after: usize,
    pub charge_after: i64,
    pub flow_paths: usize,
    pub flow_failed: usize,
    pub flow_changed_edges: usize,
    pub seconds: f64,
    /// FYM-G1q `guide.align_integer`: guide edges whose integer step across the guide was pinned to 0.
    #[serde(skip_serializing_if = "is_zero")]
    pub aligned_edges: usize,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

impl Offsets {
    /// r_xy: rot90(q_y, r) ~ q_x, from the stored edge.
    fn r_dir(&self, x: u32, y: u32) -> u8 {
        let e = self.index[&crate::mesh::ekey(x, y)] as usize;
        if x < y {
            self.rot[e]
        } else {
            (4 - self.rot[e]) & 3
        }
    }

    pub fn residual(&self, f: usize) -> I2 {
        let mut r = [0i64; 2];
        for &(e, k) in &self.face_edges[f] {
            let v = r90(self.d[e as usize], k);
            r[0] += v[0];
            r[1] += v[1];
        }
        r
    }
}

/// Build the offsets of a solved position field.
pub fn build(m: &TriMesh, pf: &PosField, clamp: bool) -> Offsets {
    let mut off = Offsets::default();
    for t in &m.triangles {
        for k in 0..3 {
            let (a, b) = crate::mesh::ekey(t[k], t[(k + 1) % 3]);
            if let std::collections::hash_map::Entry::Vacant(v) = off.index.entry((a, b)) {
                v.insert(off.edges.len() as u32);
                off.edges.push((a, b));
            }
        }
    }
    for &(a, b) in &off.edges {
        let (a, b) = (a as usize, b as usize);
        let (s, sb) = (pf.s_at(a), pf.s_at(b));
        let r = match_rot(pf.q[a], pf.n[b], pf.q[b]);
        let qb = rot90(pf.n[b], pf.q[b], r);
        let (va, vb) = (m.positions[a], m.positions[b]);
        let (ka, kb, _) = compat_index2(va, pf.n[a], pf.q[a], pf.o[a], s, vb, pf.n[b], qb, pf.o[b], sb);
        let d = [ka[0] - kb[0], ka[1] - kb[1]];
        // continuous: (o_b - o_a) in a's frame / s
        let ta = cross(pf.n[a], pf.q[a]);
        let dd = sub(pf.o[b], pf.o[a]);
        // make it compatible with d by measuring the residual of the chosen pair
        let pa = add(pf.o[a], add(scale(pf.q[a], ka[0] as f64 * s), scale(ta, ka[1] as f64 * s)));
        let tb = cross(pf.n[b], qb);
        let pb = add(pf.o[b], add(scale(qb, kb[0] as f64 * sb), scale(tb, kb[1] as f64 * sb)));
        let mis = sub(pb, pa);
        let _ = dd;
        off.rot.push(r);
        off.long_before_clamp += (d[0].abs().max(d[1].abs()) > 1) as usize;
        // a rigid lattice pinned on two parallel creases whose distance is no whole multiple of the spacing slips by
        // one row somewhere between them (a dislocation band of edges spanning two cells): clamping the offsets to
        // +-1 turns the band into one stretched row; the flow repairs any closure this breaks
        let d = if clamp { [d[0].clamp(-1, 1), d[1].clamp(-1, 1)] } else { d };
        off.d.push(d);
        off.dc.push([d[0] as f64 + dot(mis, pf.q[a]) / s, d[1] as f64 + dot(mis, ta) / s]);
    }
    off.edge_faces = vec![[u32::MAX; 2]; off.edges.len()];
    for (f, t) in m.triangles.iter().enumerate() {
        let v0 = t[0];
        let mut fe = [(0u32, 0u8); 3];
        for k in 0..3 {
            let (x, y) = (t[k], t[(k + 1) % 3]);
            let e = off.index[&crate::mesh::ekey(x, y)];
            let ef = &mut off.edge_faces[e as usize];
            if ef[0] == u32::MAX {
                ef[0] = f as u32;
            } else {
                ef[1] = f as u32;
            }
            // contribution = conv_{x->v0}(D_xy); conv_{x->v0} = R90^{-r_{v0 x}}; D_xy = D_e (x = a) or -R90^{r_e} D_e
            let r_v0x = if x == v0 { 0 } else { off.r_dir(v0, x) };
            let extra = if x < y { 0u8 } else { (off.rot[e as usize] + 2) & 3 };
            fe[k] = (e, (extra + 4 - r_v0x) & 3);
        }
        off.face_edges.push(fe);
        let rs = (off.r_dir(t[0], t[1]) + off.r_dir(t[1], t[2]) + off.r_dir(t[2], t[0])) & 3;
        off.singular.push(rs != 0);
    }
    off
}

/// Where a flow path ends: (face, carried unit, the boundary edge it leaves through: (face, unit, edge)).
type PathEnd = (u32, u8, Option<(u32, u8, u32)>);

#[derive(Clone, Copy, PartialEq)]
struct St {
    cost: f64,
    face: u32,
    k: u8,
}
impl Eq for St {}
impl PartialOrd for St {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for St {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        o.cost.partial_cmp(&self.cost).unwrap_or(std::cmp::Ordering::Equal).then(o.face.cmp(&self.face)).then(o.k.cmp(&self.k))
    }
}

fn l1(v: [f64; 2]) -> f64 {
    v[0].abs() + v[1].abs()
}

fn change_cost(off: &Offsets, e: usize, delta: I2) -> f64 {
    if let Some(&lk) = off.locked.get(e) {
        if (lk & 1 != 0 && delta[0] != 0) || (lk & 2 != 0 && delta[1] != 0) {
            return f64::INFINITY;
        }
    }
    let d = off.d[e];
    let n = [d[0] + delta[0], d[1] + delta[1]];
    let c = off.dc[e];
    let before = l1([c[0] - d[0] as f64, c[1] - d[1] as f64]);
    let after = l1([c[0] - n[0] as f64, c[1] - n[1] as f64]);
    let long = |v: I2| (v[0].abs().max(v[1].abs()) > 1) as i32 as f64;
    (after - before + 2.0 * (long(n) - long(d))).max(0.05)
}

/// FYM-G1q: the alignment constraint of mixed-integer quadrangulation (Bommes, Zimmer, Kobbelt 2009, sec. 4: a feature
/// curve must lie on an iso-line of the parametrisation) in the integer translations of route A: on every given edge
/// (a guide line's edge path on the working copy) the component of the integer offset ACROSS the edge (the frame axis
/// of `a` more perpendicular to the edge) is set to 0 and pinned, so `repair` routes every charge around the guide
/// instead of across it. Returns the number of edges pinned.
pub fn lock_across(off: &mut Offsets, pos: &[V3], q: &[V3], n: &[V3], edges: &[(u32, u32)]) -> usize {
    if off.locked.len() != off.edges.len() {
        off.locked = vec![0; off.edges.len()];
    }
    let mut k = 0;
    for &(a, b) in edges {
        let key = crate::mesh::ekey(a, b);
        let Some(&e) = off.index.get(&key) else { continue };
        let (a, b) = key;
        let ed = normalize(sub(pos[b as usize], pos[a as usize]));
        let qa = normalize(q[a as usize]);
        let ta = cross(n[a as usize], qa);
        // along q -> the step across is component 1; along t -> component 0
        let c = if dot(ed, qa).abs() >= dot(ed, ta).abs() { 1 } else { 0 };
        let e = e as usize;
        if off.locked[e] & (1 << c) == 0 {
            k += 1;
        }
        off.d[e][c] = 0;
        off.locked[e] |= 1 << c;
    }
    k
}

/// Remove the charges of regular faces by successive shortest paths. `max_pops` bounds each Dijkstra.
pub fn repair(off: &mut Offsets, max_pops: usize, rounds: usize) -> OffsetStats {
    let t0 = std::time::Instant::now();
    let nf = off.face_edges.len();
    let mut st = OffsetStats { edges: off.edges.len(), long_before_clamp: off.long_before_clamp, singular_faces: off.singular.iter().filter(|&&s| s).count(), ..Default::default() };
    let charge = |off: &Offsets| -> (usize, i64) {
        let mut n = 0;
        let mut c = 0;
        for f in 0..nf {
            if off.singular[f] {
                continue;
            }
            let r = off.residual(f);
            if r != [0, 0] {
                n += 1;
                c += r[0].abs() + r[1].abs();
            }
        }
        (n, c)
    };
    (st.charged_faces_before, st.charge_before) = charge(off);
    let d0 = off.d.clone();
    let units: [I2; 4] = [[1, 0], [0, 1], [-1, 0], [0, -1]];
    let kof = |u: I2| -> u8 { units.iter().position(|&x| x == u).unwrap() as u8 };
    let mut dist: HashMap<(u32, u8), f64> = HashMap::new();
    let mut pred: HashMap<(u32, u8), (u32, u8, u32)> = HashMap::new();
    for _ in 0..rounds {
        let mut progress = false;
        for f0 in 0..nf {
            if off.singular[f0] {
                continue;
            }
            let mut guard = 0;
            loop {
                let r = off.residual(f0);
                if r == [0, 0] || guard > 8 {
                    break;
                }
                guard += 1;
                let u: I2 = if r[0] != 0 { [r[0].signum(), 0] } else { [0, r[1].signum()] };
                // Dijkstra over (face, carried unit k)
                dist.clear();
                pred.clear();
                let mut heap = BinaryHeap::new();
                let k0 = kof(u);
                dist.insert((f0 as u32, k0), 0.0);
                heap.push(St { cost: 0.0, face: f0 as u32, k: k0 });
                let mut pops = 0usize;
                // end: (face reached via edge, its k) or boundary edge (face, k, edge)
                let mut end: Option<PathEnd> = None;
                while let Some(St { cost, face, k }) = heap.pop() {
                    if cost > *dist.get(&(face, k)).unwrap_or(&f64::INFINITY) {
                        continue;
                    }
                    pops += 1;
                    if pops > max_pops {
                        break;
                    }
                    if face as usize != f0 {
                        // terminal tests on arrival
                        let c = units[k as usize];
                        let rr = off.residual(face as usize);
                        if off.singular[face as usize] || rr[0] * c[0] + rr[1] * c[1] < 0 {
                            end = Some((face, k, None));
                            break;
                        }
                    }
                    let c = units[k as usize];
                    for &(e, kfe) in &off.face_edges[face as usize] {
                        // delta with R90^{kfe} delta = -c
                        let delta = r90([-c[0], -c[1]], (4 - kfe) & 3);
                        let w = change_cost(off, e as usize, delta);
                        if !w.is_finite() {
                            // a pinned component (FYM-G1q): not a way for the charge
                            continue;
                        }
                        let ef = off.edge_faces[e as usize];
                        let g = if ef[0] == face { ef[1] } else { ef[0] };
                        if g == u32::MAX {
                            // boundary edge: the charge leaves the mesh
                            if end.is_none() {
                                end = Some((face, k, Some((face, k, e))));
                            }
                            continue;
                        }
                        let kge = off.face_edges[g as usize].iter().find(|x| x.0 == e).unwrap().1;
                        let cg = r90(delta, kge);
                        let kg = kof(cg);
                        let nc = cost + w;
                        if nc < *dist.get(&(g, kg)).unwrap_or(&f64::INFINITY) {
                            dist.insert((g, kg), nc);
                            pred.insert((g, kg), (face, k, e));
                            heap.push(St { cost: nc, face: g, k: kg });
                        }
                    }
                    if end.is_some() {
                        break;
                    }
                }
                let Some((ef, ek, bnd)) = end else {
                    st.flow_failed += 1;
                    break;
                };
                // apply the path
                let apply = |off: &mut Offsets, face: u32, k: u8, e: u32| {
                    let kfe = off.face_edges[face as usize].iter().find(|x| x.0 == e).unwrap().1;
                    let c = units[k as usize];
                    let delta = r90([-c[0], -c[1]], (4 - kfe) & 3);
                    let d = &mut off.d[e as usize];
                    d[0] += delta[0];
                    d[1] += delta[1];
                };
                if let Some((bf, bk, be)) = bnd {
                    apply(off, bf, bk, be);
                }
                let mut cur = (ef, ek);
                while let Some(&(pf, pk, e)) = pred.get(&cur) {
                    apply(off, pf, pk, e);
                    cur = (pf, pk);
                    if cur == (f0 as u32, k0) {
                        break;
                    }
                }
                st.flow_paths += 1;
                progress = true;
            }
        }
        if !progress {
            break;
        }
    }
    (st.charged_faces_after, st.charge_after) = charge(off);
    st.flow_changed_edges = off.d.iter().zip(&d0).filter(|(a, b)| a != b).count();
    for d in &off.d {
        let (x, y) = (d[0].abs(), d[1].abs());
        match (x, y) {
            (0, 0) => st.zero_edges += 1,
            (1, 0) | (0, 1) => st.unit_edges += 1,
            (1, 1) => st.diagonal_edges += 1,
            _ => st.long_edges += 1,
        }
    }
    st.seconds = t0.elapsed().as_secs_f64();
    let _ = r90f;
    st
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two triangles (0,1,2), (0,2,3); face 0 carries a charge (0, 1).
    fn two_faces() -> Offsets {
        let edges = vec![(0, 1), (1, 2), (0, 2), (2, 3), (0, 3)];
        let index = edges.iter().enumerate().map(|(i, &e)| (e, i as u32)).collect();
        let d = vec![[1, 0], [0, 1], [1, 0], [-1, 1], [0, 1]];
        let mut dc: Vec<[f64; 2]> = d.iter().map(|v: &I2| [v[0] as f64, v[1] as f64]).collect();
        dc[1] = [0.0, 0.0];
        Offsets {
            edges,
            index,
            rot: vec![0; 5],
            d,
            dc,
            face_edges: vec![[(0, 0), (1, 0), (2, 2)], [(2, 0), (3, 0), (4, 2)]],
            singular: vec![false, false],
            edge_faces: vec![[0, u32::MAX], [0, u32::MAX], [0, 1], [1, u32::MAX], [1, u32::MAX]],
            long_before_clamp: 0,
            locked: Vec::new(),
        }
    }

    #[test]
    fn g1q_repair_takes_the_cheap_edge_without_pins() {
        let mut off = two_faces();
        assert_eq!(off.residual(0), [0, 1]);
        let st = repair(&mut off, 1000, 4);
        assert_eq!(st.charge_after, 0);
        assert!(off.d[0] != [1, 0] || off.d[1] != [0, 1], "the unpinned repair leaves through a boundary edge of face 0");
        assert_eq!(off.d[2], [1, 0], "and does not cross the shared edge (0,2)");
    }

    #[test]
    fn g1q_repair_never_changes_a_pinned_component() {
        let mut off = two_faces();
        off.locked = vec![0; 5];
        off.locked[0] = 2;
        off.locked[1] = 2;
        let st = repair(&mut off, 1000, 4);
        assert_eq!(st.charge_after, 0, "the charge leaves through face 1");
        assert_eq!(off.d[0][1], 0);
        assert_eq!(off.d[1][1], 1);
        assert_ne!(off.d[2], [1, 0], "it crossed the shared edge (0,2)");
    }

    #[test]
    fn g1q_lock_across_zeroes_the_step_across_the_edge() {
        let mut off = two_faces();
        // edge (0,1) runs along q = x: the step across it is component 1
        off.d[0] = [1, 1];
        let pos = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let q = [[1.0, 0.0, 0.0]; 4];
        let n = [[0.0, 0.0, 1.0]; 4];
        assert_eq!(lock_across(&mut off, &pos, &q, &n, &[(1, 0)]), 1);
        assert_eq!(off.d[0], [1, 0]);
        assert_eq!(off.locked[0], 2);
        // edge (0,3) runs along t = y: component 0
        off.d[4] = [1, 1];
        lock_across(&mut off, &pos, &q, &n, &[(0, 3)]);
        assert_eq!(off.d[4], [0, 1]);
        assert_eq!(off.locked[4], 1);
    }
}
