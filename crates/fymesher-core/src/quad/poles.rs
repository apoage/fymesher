//! FYM-Q3: valence optimisation of a quad(-dominant) mesh by local topological operations (opt-in `quad.pole_ops`).
//!
//! Method: Tarini, Pietroni, Cignoni, Panozzo, Puppo, "Practical Quad Mesh Simplification", Computer Graphics Forum
//! 29(2) (Eurographics 2010), the local operations of its §4 used for valence optimisation: **edge rotation** (the edge
//! shared by two quads turns to one of the two other diagonals of their hexagon: its two ends lose one edge, two
//! opposite hexagon corners gain one) and **diagonal collapse** (a quad's two opposite corners merge; the other two lose
//! one edge). An operation is applied only when it strictly lowers the valence energy `E = sum (val(v) - 4)^2` over the
//! vertices it may change (interior, not snapped to a crease / corner: their valence is left alone), keeps every
//! valence >= 3, adds no topological defect, and its new quads are valid (`quad_quality` > `MIN_QUALITY`, facing the
//! same side as the faces they replace). Adjacent 3-5 pole pairs (dislocations) move under edge rotations and cancel
//! where two meet; two valence-3 corners of one quad cancel by its diagonal collapse. Passes repeat until nothing
//! improves (at most `max_passes`). Positions are not optimised here (the caller's relax / refit does that); a merged
//! vertex sits at the midpoint projected onto the reference surface.

use super::extract::quad_quality;
use super::poly::{defects, PolyMesh};
use crate::bvh::{Bvh, Prim};
use crate::math::*;
use crate::mesh::ekey;
use serde::Serialize;
use std::collections::HashSet;

/// Minimum `quad_quality` of a quad an operation makes.
pub const MIN_QUALITY: f64 = 0.1;

/// What [`reduce_poles`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct PoleOpsStats {
    pub passes: usize,
    pub rotations: usize,
    pub collapses: usize,
    /// valence energy over the free vertices before / after
    pub energy_before: usize,
    pub energy_after: usize,
}

impl PoleOpsStats {
    pub fn add(&mut self, o: PoleOpsStats) {
        self.passes += o.passes;
        self.rotations += o.rotations;
        self.collapses += o.collapses;
        self.energy_before += o.energy_before;
        self.energy_after += o.energy_after;
    }
}

fn dev2(k: i64) -> i64 {
    (k - 4) * (k - 4)
}

fn is_irr(k: i64) -> i64 {
    i64::from(k != 4)
}

/// Valence per vertex and whether a vertex may change valence (interior, manifold, `fixed` false).
fn valences(pm: &PolyMesh, fixed: &[bool]) -> (Vec<i64>, Vec<bool>) {
    let n = pm.positions.len();
    let mut val = vec![0i64; n];
    let mut free = vec![true; n];
    for (&(a, b), fs) in &pm.edge_faces() {
        val[a as usize] += 1;
        val[b as usize] += 1;
        if fs.len() != 2 {
            free[a as usize] = false;
            free[b as usize] = false;
        }
    }
    for (v, f) in free.iter_mut().enumerate() {
        if val[v] == 0 || fixed.get(v).copied().unwrap_or(false) {
            *f = false;
        }
    }
    (val, free)
}

fn energy(val: &[i64], free: &[bool]) -> usize {
    val.iter().zip(free).filter(|(_, &f)| f).map(|(&k, _)| dev2(k) as usize).sum()
}

fn unit_normal(pm: &PolyMesh, f: &[u32]) -> V3 {
    let p: Vec<V3> = f.iter().map(|&v| pm.positions[v as usize]).collect();
    let mut n = [0.0; 3];
    for w in p[1..].windows(2) {
        n = add(n, cross(sub(w[0], p[0]), sub(w[1], p[0])));
    }
    normalize(n)
}

fn quad_ok(pm: &PolyMesh, q: &[u32; 4], n_ref: V3) -> bool {
    let p = [pm.positions[q[0] as usize], pm.positions[q[1] as usize], pm.positions[q[2] as usize], pm.positions[q[3] as usize]];
    quad_quality(p, 80.0) > MIN_QUALITY && dot(unit_normal(pm, q), n_ref) > 0.0
}

fn tri_unflipped_vs_bvh(p0: V3, p1: V3, p2: V3, old_normals: &[V3], bvh: Option<&Bvh>) -> bool {
    let raw = tri_normal_raw(p0, p1, p2);
    let len = norm(raw);
    if len.is_nan() || degenerate_area(len, &[p0, p1, p2], 1e-15) {
        return false;
    }
    let nt = scale(raw, 1.0 / len);
    if old_normals.iter().any(|&on| {
        let d = dot(nt, on);
        d.is_nan() || d <= 0.0
    }) {
        return false;
    }
    if let Some(b) = bvh {
        let cen = scale(add(add(p0, p1), p2), 1.0 / 3.0);
        if let Some(h) = b.closest(cen) {
            if let Prim::Tri(ra, rb, rc) = b.prim(h.prim) {
                let rraw = tri_normal_raw(ra, rb, rc);
                let rlen = norm(rraw);
                if !degenerate_area(rlen, &[ra, rb, rc], 1e-15) && dot(nt, scale(rraw, 1.0 / rlen)) <= 0.0 {
                    return false;
                }
            }
        }
    }
    true
}

/// Every possible triangulated sub-triangle of `f` (both diagonals for a quad) must have positive area, face the same
/// side as `old_normals`, and — when `bvh` is provided — face the same side as the nearest reference triangle.
fn face_tris_ok(pm: &PolyMesh, f: &[u32], old_normals: &[V3], bvh: Option<&Bvh>) -> bool {
    match f.len() {
        3 => tri_unflipped_vs_bvh(
            pm.positions[f[0] as usize],
            pm.positions[f[1] as usize],
            pm.positions[f[2] as usize],
            old_normals,
            bvh,
        ),
        4 => {
            let p = [
                pm.positions[f[0] as usize],
                pm.positions[f[1] as usize],
                pm.positions[f[2] as usize],
                pm.positions[f[3] as usize],
            ];
            tri_unflipped_vs_bvh(p[0], p[1], p[2], old_normals, bvh)
                && tri_unflipped_vs_bvh(p[0], p[2], p[3], old_normals, bvh)
                && tri_unflipped_vs_bvh(p[0], p[1], p[3], old_normals, bvh)
                && tri_unflipped_vs_bvh(p[1], p[2], p[3], old_normals, bvh)
        }
        _ => {
            if f.len() < 3 {
                return false;
            }
            let p0 = pm.positions[f[0] as usize];
            (1..f.len() - 1).all(|k| {
                tri_unflipped_vs_bvh(p0, pm.positions[f[k] as usize], pm.positions[f[k + 1] as usize], old_normals, bvh)
            })
        }
    }
}

fn count_flipped_vs_bvh(pm: &PolyMesh, bvh: &Bvh) -> usize {
    let tm = pm.triangulate();
    (0..tm.n_faces())
        .filter(|&f| {
            let (a, b, c) = tm.tri(f);
            let cen = scale(add(add(a, b), c), 1.0 / 3.0);
            bvh.closest(cen)
                .map(|h| match bvh.prim(h.prim) {
                    Prim::Tri(ra, rb, rc) => dot(tm.face_normal(f), normalize(tri_normal_raw(ra, rb, rc))) <= 0.0,
                    Prim::Seg(_, _) => false,
                })
                .unwrap_or(false)
        })
        .count()
}

/// A candidate edge rotation: (energy change, new quad 1, new quad 2, new edge).
type Rotation = (i64, [u32; 4], [u32; 4], (u32, u32));

/// One pass of edge rotations in edge order; returns the number applied.
fn rotate_pass(pm: &mut PolyMesh, val: &mut [i64], free: &[bool], bvh: Option<&Bvh>, flip0: usize) -> usize {
    let ef = pm.edge_faces();
    let vf = pm.vertex_faces();
    let def0 = defects(pm);
    let comp0 = pm.n_components();
    let snap_faces = pm.faces.clone();
    let snap_val = val.to_vec();
    let mut touched = vec![false; pm.faces.len()];
    let mut new_edges: HashSet<(u32, u32)> = HashSet::new();
    let mut n = 0;
    for fs in ef.values() {
        if fs.len() != 2 {
            continue;
        }
        let (f1, i1) = (fs[0].0 as usize, fs[0].1 as usize);
        let f2 = fs[1].0 as usize;
        if touched[f1] || touched[f2] || pm.faces[f1].len() != 4 || pm.faces[f2].len() != 4 {
            continue;
        }
        let a1 = &pm.faces[f1];
        let (u, v, a, b) = (a1[i1], a1[(i1 + 1) % 4], a1[(i1 + 2) % 4], a1[(i1 + 3) % 4]);
        let b2 = &pm.faces[f2];
        let Some(j) = (0..4).find(|&j| b2[j] == v && b2[(j + 1) % 4] == u) else { continue };
        let (c, d) = (b2[(j + 2) % 4], b2[(j + 3) % 4]);
        let hex = [u, c, d, v, a, b];
        if (0..6).any(|i| (i + 1..6).any(|k| hex[i] == hex[k])) {
            continue;
        }
        if !free[u as usize] || !free[v as usize] || val[u as usize] < 4 || val[v as usize] < 4 {
            continue;
        }
        let (vu, vv) = (val[u as usize], val[v as usize]);
        let base = dev2(vu - 1) - dev2(vu) + dev2(vv - 1) - dev2(vv);
        let base_irr = is_irr(vu - 1) - is_irr(vu) + is_irr(vv - 1) - is_irr(vv);
        let gain = |x: u32| dev2(val[x as usize] + 1) - dev2(val[x as usize]);
        let gain_irr = |x: u32| is_irr(val[x as usize] + 1) - is_irr(val[x as usize]);
        let n1 = unit_normal(pm, &pm.faces[f1]);
        let n2 = unit_normal(pm, &pm.faces[f2]);
        let n_ref = normalize(add(n1, n2));
        let uv_edge = ekey(u, v);
        // option A: new edge c-a; option B: new edge d-b
        let mut best: Option<Rotation> = None;
        for (x, y, q1, q2) in [(c, a, [c, d, v, a], [a, b, u, c]), (d, b, [d, v, a, b], [b, u, c, d])] {
            if !free[x as usize] || !free[y as usize] {
                continue;
            }
            let de = base + gain(x) + gain(y);
            let d_irr = base_irr + gain_irr(x) + gain_irr(y);
            if de >= 0 || d_irr > 0 || best.as_ref().is_some_and(|bb| bb.0 <= de) {
                continue;
            }
            let e = ekey(x, y);
            if ef.contains_key(&e) || new_edges.contains(&e) {
                continue;
            }
            // Reject double-diagonal quads (where both diagonals already exist as polygon edges -> tri_nonmanifold_edges).
            let has_edge = |p: u32, q: u32| {
                let k = ekey(p, q);
                k != uv_edge && (ef.contains_key(&k) || new_edges.contains(&k))
            };
            if (has_edge(q1[0], q1[2]) && has_edge(q1[1], q1[3])) || (has_edge(q2[0], q2[2]) && has_edge(q2[1], q2[3])) {
                continue;
            }
            if !quad_ok(pm, &q1, n_ref) || !quad_ok(pm, &q2, n_ref) {
                continue;
            }
            let (nq1, nq2) = (unit_normal(pm, &q1), unit_normal(pm, &q2));
            if dot(nq1, n1) <= 0.0 || dot(nq1, n2) <= 0.0 || dot(nq2, n1) <= 0.0 || dot(nq2, n2) <= 0.0 {
                continue;
            }
            if !face_tris_ok(pm, &q1, &[n1, n2], bvh) || !face_tris_ok(pm, &q2, &[n1, n2], bvh) {
                continue;
            }
            if vf[x as usize]
                .iter()
                .map(|&fo| fo as usize)
                .any(|fo| fo != f1 && fo != f2 && pm.faces[fo].contains(&y) && !face_tris_ok(pm, &pm.faces[fo], &[], bvh))
            {
                continue;
            }
            best = Some((de, q1, q2, (x, y)));
        }
        if let Some((_, q1, q2, (x, y))) = best {
            pm.faces[f1] = q1.to_vec();
            pm.faces[f2] = q2.to_vec();
            touched[f1] = true;
            touched[f2] = true;
            val[u as usize] -= 1;
            val[v as usize] -= 1;
            val[x as usize] += 1;
            val[y as usize] += 1;
            new_edges.insert(ekey(x, y));
            n += 1;
        }
    }
    if n > 0
        && (defects(pm) > def0
            || pm.n_components() != comp0
            || bvh.is_some_and(|b| count_flipped_vs_bvh(pm, b) > flip0))
    {
        pm.faces = snap_faces;
        val.copy_from_slice(&snap_val);
        return 0;
    }
    n
}

/// One pass of diagonal collapses (each checked on the whole mesh); returns the number applied. Merged-away vertices
/// stay in `positions` unreferenced (the caller compacts).
fn collapse_pass(pm: &mut PolyMesh, val: &mut [i64], free: &[bool], bvh: Option<&Bvh>, flip0: usize) -> usize {
    let mut n = 0;
    let mut def0 = defects(pm);
    let comp0 = pm.n_components();
    let mut fi = 0;
    while fi < pm.faces.len() {
        let f = pm.faces[fi].clone();
        if f.len() != 4 {
            fi += 1;
            continue;
        }
        let mut done = false;
        for (p, q, r, s) in [(f[0], f[2], f[1], f[3]), (f[1], f[3], f[0], f[2])] {
            if ![p, q, r, s].iter().all(|&x| free[x as usize])
                || val[p as usize] < 3
                || val[q as usize] < 3
                || val[r as usize] < 4
                || val[s as usize] < 4
            {
                continue;
            }
            let (vp, vq) = (val[p as usize], val[q as usize]);
            let (vr, vs) = (val[r as usize], val[s as usize]);
            if vp + vq - 2 < 3 {
                continue;
            }
            let de = dev2(vp + vq - 2) - dev2(vp) - dev2(vq) + dev2(vr - 1) - dev2(vr) + dev2(vs - 1) - dev2(vs);
            let d_irr = is_irr(vp + vq - 2) - is_irr(vp) - is_irr(vq) + is_irr(vr - 1) - is_irr(vr) + is_irr(vs - 1) - is_irr(vs);
            if de >= 0 || d_irr > 0 {
                continue;
            }
            let m = mid(pm.positions[p as usize], pm.positions[q as usize]);
            let m = bvh.and_then(|b| b.closest(m)).map(|h| h.point).unwrap_or(m);
            let mut next = pm.clone();
            next.positions[p as usize] = m;
            next.faces.remove(fi);
            let mut changed = Vec::new();
            let mut bad = false;
            for (k, g) in next.faces.iter_mut().enumerate() {
                let had = g.contains(&p) || g.contains(&q);
                if !had {
                    continue;
                }
                let old_n = unit_normal(pm, g);
                for x in g.iter_mut() {
                    if *x == q {
                        *x = p;
                    }
                }
                let mut s2 = g.clone();
                s2.sort_unstable();
                s2.dedup();
                if s2.len() != g.len() {
                    bad = true;
                    break;
                }
                changed.push((k, old_n));
            }
            if bad {
                continue;
            }
            if changed
                .iter()
                .any(|&(k, old_n)| dot(unit_normal(&next, &next.faces[k]), old_n) <= 0.0 || !face_tris_ok(&next, &next.faces[k], &[old_n], bvh))
            {
                continue;
            }
            if changed.iter().any(|&(k, _)| {
                let g = &next.faces[k];
                g.len() == 4 && {
                    let pp = [next.positions[g[0] as usize], next.positions[g[1] as usize], next.positions[g[2] as usize], next.positions[g[3] as usize]];
                    quad_quality(pp, 80.0) <= MIN_QUALITY
                }
            }) {
                continue;
            }
            let d1 = defects(&next);
            if d1 > def0 || next.n_components() != comp0 || bvh.is_some_and(|b| count_flipped_vs_bvh(&next, b) > flip0) {
                continue;
            }
            *pm = next;
            def0 = d1;
            val[p as usize] = vp + vq - 2;
            val[q as usize] = 0;
            val[r as usize] -= 1;
            val[s as usize] -= 1;
            n += 1;
            done = true;
            break;
        }
        if !done {
            fi += 1;
        }
    }
    n
}

/// Lower the valence energy of `pm` by edge rotations and diagonal collapses (see the module doc). `fixed[v]` keeps
/// vertex `v`'s valence (crease / corner snaps). Returns the stats; merged-away vertices are left unreferenced in
/// `positions` (callers compact together with their per-vertex arrays).
pub fn reduce_poles(pm: &mut PolyMesh, fixed: &[bool], bvh: Option<&Bvh>, max_passes: usize) -> PoleOpsStats {
    let (mut val, mut free) = valences(pm, fixed);
    let flip0 = bvh.map_or(0, |b| count_flipped_vs_bvh(pm, b));
    let mut st = PoleOpsStats { energy_before: energy(&val, &free), ..Default::default() };
    for _ in 0..max_passes {
        st.passes += 1;
        let r = rotate_pass(pm, &mut val, &free, bvh, flip0);
        let c = collapse_pass(pm, &mut val, &free, bvh, flip0);
        st.rotations += r;
        st.collapses += c;
        if r + c == 0 {
            break;
        }
        // a collapse can change which vertices are free (a merged vertex keeps its own state); recompute exactly
        let (v2, f2) = valences(pm, fixed);
        val = v2;
        free = f2;
    }
    st.energy_after = energy(&val, &free);
    st
}

/// Drop unreferenced vertices of `pm` and the matching entries of `flags` (same order as `PolyMesh::compact`).
pub fn compact_with(pm: &mut PolyMesh, flags: &mut Vec<u8>) {
    let mut map = vec![u32::MAX; pm.positions.len()];
    let mut pos = Vec::new();
    let mut fl = Vec::new();
    for f in &mut pm.faces {
        for v in f.iter_mut() {
            if map[*v as usize] == u32::MAX {
                map[*v as usize] = pos.len() as u32;
                pos.push(pm.positions[*v as usize]);
                fl.push(flags.get(*v as usize).copied().unwrap_or(0));
            }
            *v = map[*v as usize];
        }
    }
    pm.positions = pos;
    *flags = fl;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flat n x n quad grid in the z = 0 plane.
    fn grid(n: usize) -> PolyMesh {
        let mut positions = Vec::new();
        for j in 0..=n {
            for i in 0..=n {
                positions.push([i as f64, j as f64, 0.0]);
            }
        }
        let id = |i: usize, j: usize| (j * (n + 1) + i) as u32;
        let faces = (0..n).flat_map(|j| (0..n).map(move |i| vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)])).collect();
        PolyMesh { positions, faces }
    }

    fn irregular(pm: &PolyMesh) -> usize {
        let (val, free) = valences(pm, &[]);
        (0..val.len()).filter(|&v| free[v] && val[v] != 4).count()
    }

    #[test]
    fn q3_edge_rotation_undoes_a_rotated_edge() {
        // rotate one interior edge of a regular grid by hand: 2 valence-5 + 2 valence-3 poles appear; reduce_poles
        // must remove all four (energy 4 -> 0) and keep the mesh valid
        let mut pm = grid(8);
        let ef = pm.edge_faces();
        let e = (pm.positions.len() as u32 / 2, pm.positions.len() as u32 / 2 + 1);
        let fs = &ef[&e];
        let (f1, i1) = (fs[0].0 as usize, fs[0].1 as usize);
        let f2 = fs[1].0 as usize;
        let a1 = pm.faces[f1].clone();
        let (u, v, a, b) = (a1[i1], a1[(i1 + 1) % 4], a1[(i1 + 2) % 4], a1[(i1 + 3) % 4]);
        let b2 = pm.faces[f2].clone();
        let j = (0..4).find(|&j| b2[j] == v && b2[(j + 1) % 4] == u).unwrap();
        let (c, d) = (b2[(j + 2) % 4], b2[(j + 3) % 4]);
        pm.faces[f1] = vec![c, d, v, a];
        pm.faces[f2] = vec![a, b, u, c];
        assert_eq!(defects(&pm), 0);
        assert_eq!(irregular(&pm), 4);
        let st = reduce_poles(&mut pm, &[], None, 8);
        assert_eq!(irregular(&pm), 0, "{st:?}");
        assert_eq!(defects(&pm), 0);
        assert!(st.rotations >= 1 && st.energy_after < st.energy_before, "{st:?}");
    }

    #[test]
    fn q3_regular_grid_and_fixed_vertices_are_left_alone() {
        let mut pm = grid(6);
        let before = pm.clone();
        let st = reduce_poles(&mut pm, &[], None, 8);
        assert_eq!(st.rotations + st.collapses, 0);
        assert_eq!(pm.faces, before.faces);
        // the rotated-edge grid with all vertices fixed: nothing may change
        let mut pm = grid(8);
        let ef = pm.edge_faces();
        let e = (pm.positions.len() as u32 / 2, pm.positions.len() as u32 / 2 + 1);
        let fs = &ef[&e];
        let (f1, i1) = (fs[0].0 as usize, fs[0].1 as usize);
        let f2 = fs[1].0 as usize;
        let a1 = pm.faces[f1].clone();
        let (u, v, a, b) = (a1[i1], a1[(i1 + 1) % 4], a1[(i1 + 2) % 4], a1[(i1 + 3) % 4]);
        let b2 = pm.faces[f2].clone();
        let j = (0..4).find(|&j| b2[j] == v && b2[(j + 1) % 4] == u).unwrap();
        let (c, d) = (b2[(j + 2) % 4], b2[(j + 3) % 4]);
        pm.faces[f1] = vec![c, d, v, a];
        pm.faces[f2] = vec![a, b, u, c];
        let fixed = vec![true; pm.positions.len()];
        let snap = pm.clone();
        let st = reduce_poles(&mut pm, &fixed, None, 8);
        assert_eq!(st.rotations + st.collapses, 0);
        assert_eq!(pm.faces, snap.faces);
    }

    #[test]
    fn q3_diagonal_collapse_cancels_a_valence_3_pair() {
        // inverse diagonal collapse at an interior grid vertex c: c splits into c1 (towards n0) and c2 (towards n2) and
        // the quad [c1, n1, c2, n3] is inserted: c1, c2 get valence 3, n1, n3 valence 5 (energy 4)
        let mut pm = grid(8);
        let c = 4 * 9 + 4u32;
        let mut ring: Vec<[u32; 4]> = Vec::new();
        let mut idx: Vec<usize> = Vec::new();
        for (fi, f) in pm.faces.iter().enumerate() {
            if let Some(k) = f.iter().position(|&x| x == c) {
                ring.push([f[k], f[(k + 1) % 4], f[(k + 2) % 4], f[(k + 3) % 4]]);
                idx.push(fi);
            }
        }
        assert_eq!(ring.len(), 4);
        // order the fan: face i = [c, n_i, m_i, n_{i+1}]
        let mut order = vec![0usize];
        while order.len() < 4 {
            let last = ring[*order.last().unwrap()];
            order.push((0..4).find(|&k| ring[k][1] == last[3]).unwrap());
        }
        let f = |i: usize| ring[order[i]];
        let n: Vec<u32> = (0..4).map(|i| f(i)[1]).collect();
        let m: Vec<u32> = (0..4).map(|i| f(i)[2]).collect();
        let pc = pm.positions[c as usize];
        let c2 = pm.positions.len() as u32;
        let towards = |q: V3| add(pc, scale(sub(q, pc), 0.3));
        pm.positions.push(towards(pm.positions[n[2] as usize]));
        pm.positions[c as usize] = towards(pm.positions[n[0] as usize]);
        pm.faces[idx[order[0]]] = vec![c, n[0], m[0], n[1]];
        pm.faces[idx[order[3]]] = vec![c, n[3], m[3], n[0]];
        pm.faces[idx[order[1]]] = vec![c2, n[1], m[1], n[2]];
        pm.faces[idx[order[2]]] = vec![c2, n[2], m[2], n[3]];
        pm.faces.push(vec![c, n[1], c2, n[3]]);
        assert_eq!(defects(&pm), 0);
        assert_eq!(irregular(&pm), 4);
        let st = reduce_poles(&mut pm, &[], None, 8);
        assert_eq!(irregular(&pm), 0, "{st:?}");
        assert_eq!(defects(&pm), 0);
        assert!(st.energy_after < st.energy_before);
        // a closed quad cube (all 8 corners valence 3, the topological minimum) has no valid improving operation
        let mut cube = PolyMesh {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.], [0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.]],
            faces: vec![vec![0, 3, 2, 1], vec![4, 5, 6, 7], vec![0, 1, 5, 4], vec![1, 2, 6, 5], vec![2, 3, 7, 6], vec![3, 0, 4, 7]],
        };
        let st = reduce_poles(&mut cube, &[], None, 8);
        assert_eq!(st.rotations + st.collapses, 0, "{st:?}");
        assert_eq!(defects(&cube), 0);
    }

    #[test]
    fn q3_nan_triangles_are_rejected_not_accepted() {
        let up = [[0.0, 0.0, 1.0]];
        // NaN vertex: every comparison with NaN is false, so the guards must be written as "not (x > 0)"
        let nan = f64::NAN;
        assert!(!tri_unflipped_vs_bvh([nan, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], &up, None));
        assert!(!tri_unflipped_vs_bvh([0.0, 0.0, nan], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], &up, None));
        // a healthy counter-clockwise triangle still passes
        assert!(tri_unflipped_vs_bvh([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], &up, None));
    }

    #[test]
    fn q3_compact_with_keeps_flags_in_step() {
        let mut pm = PolyMesh { positions: vec![[0.; 3], [1., 0., 0.], [9., 9., 9.], [1., 1., 0.], [0., 1., 0.]], faces: vec![vec![0, 1, 3, 4]] };
        let mut fl = vec![0u8, 1, 7, 2, 0];
        compact_with(&mut pm, &mut fl);
        assert_eq!(pm.positions.len(), 4);
        assert_eq!(fl, vec![0, 1, 2, 0]);
    }
}
