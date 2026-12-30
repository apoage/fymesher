// SPDX-License-Identifier: GPL-3.0-or-later
//! Quad extraction per patch (QEx-style, Ebke et al. 2013: integer grid points located in a per-patch
//! parameterisation; quadretopology's patch patterns for 3/5/6-sided patches).
//!
//! Each patch is mapped bijectively onto a convex domain (Tutte embedding with clamped cotangent weights: a rectangle
//! [0, U] x [0, V] for 4 sides, a regular n-gon for 3, 5, 6 sides), its boundary placed by arc length per arc so that
//! neighbouring patches agree on every shared arc point. Grid points are located in the domain and lifted to the
//! surface by barycentric interpolation. Shared vertices (nodes, arc points) get one id. Generic: no shape assumed.

#![allow(clippy::needless_range_loop)] // index-parallel geometry arrays
use crate::dynmesh::DynMesh;
use crate::layout::{Arcs, Patch};
use crate::quantize::Quant;
use fymesher_core::math::*;
use fymesher_core::quad::poly::PolyMesh;
use std::collections::HashMap;

pub struct Extracted {
    pub pm: PolyMesh,
    pub flags: Vec<u8>,
    pub unlocated: usize,
}

struct Out {
    pos: Vec<V3>,
    flags: Vec<u8>,
    faces: Vec<Vec<u32>>,
}

impl Out {
    fn add(&mut self, p: V3, fl: u8) -> u32 {
        self.pos.push(p);
        self.flags.push(fl);
        (self.pos.len() - 1) as u32
    }
}

/// Point on a polyline of mesh vertices at arc-length fraction `t`.
fn polyline_at(m: &DynMesh, vs: &[u32], cum: &[f64], t: f64) -> V3 {
    let total = *cum.last().unwrap();
    let s = t * total;
    let k = match cum.binary_search_by(|x| x.partial_cmp(&s).unwrap()) {
        Ok(k) => return m.pos[vs[k] as usize],
        Err(k) => k.clamp(1, cum.len() - 1),
    };
    let (a, b) = (cum[k - 1], cum[k]);
    let u = if b > a { (s - a) / (b - a) } else { 0.0 };
    lerp(m.pos[vs[k - 1] as usize], m.pos[vs[k] as usize], u)
}

fn cumlen(m: &DynMesh, vs: &[u32]) -> Vec<f64> {
    let mut c = vec![0.0];
    for w in vs.windows(2) {
        c.push(c.last().unwrap() + dist(m.pos[w[0] as usize], m.pos[w[1] as usize]));
    }
    c
}

/// Tutte embedding of a disk patch with fixed boundary UVs (clamped cotangent weights; positive weights -> a
/// bijection onto a convex domain). Returns local vertex list, local triangles, UVs.
fn embed(m: &DynMesh, faces: &[u32], wedge: &HashMap<(u32, u32), usize>, wv: &[u32], fixed: &HashMap<usize, [f64; 2]>) -> (Vec<u32>, Vec<[usize; 3]>, Vec<[f64; 2]>) {
    // local vertices = corner wedges (a vertex on an inner cut appears once per side)
    let verts: Vec<u32> = wv.to_vec();
    let mut tris = Vec::with_capacity(faces.len());
    for &f in faces {
        let t = m.tri[f as usize];
        tris.push([wedge[&(f, t[0])], wedge[&(f, t[1])], wedge[&(f, t[2])]]);
    }
    let fixed: HashMap<u32, [f64; 2]> = fixed.iter().map(|(&k, &v)| (k as u32, v)).collect();
    let n = verts.len();
    // weights
    let mut w: HashMap<(usize, usize), f64> = HashMap::new();
    for lt in &tris {
        for k in 0..3 {
            let (i, j, o) = (lt[k], lt[(k + 1) % 3], lt[(k + 2) % 3]);
            let (pi, pj, po) = (m.pos[verts[i] as usize], m.pos[verts[j] as usize], m.pos[verts[o] as usize]);
            let (u, v) = (sub(pi, po), sub(pj, po));
            let cr = norm(cross(u, v)).max(1e-30);
            let cot = dot(u, v) / cr;
            let key = (i.min(j), i.max(j));
            *w.entry(key).or_insert(0.0) += 0.5 * cot;
        }
    }
    let mut nb: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for (&(i, j), &c) in &w {
        let c = c.max(0.02);
        nb[i].push((j, c));
        nb[j].push((i, c));
    }
    for l in &mut nb {
        l.sort_by_key(|a| a.0);
    }
    let mut uv = vec![[0.0f64; 2]; n];
    let mut is_fixed = vec![false; n];
    let mut cen = [0.0, 0.0];
    let mut nfix = 0.0;
    for i in 0..verts.len() {
        if let Some(&p) = fixed.get(&(i as u32)) {
            uv[i] = p;
            is_fixed[i] = true;
            cen[0] += p[0];
            cen[1] += p[1];
            nfix += 1.0;
        }
    }
    if nfix > 0.0 {
        cen = [cen[0] / nfix, cen[1] / nfix];
    }
    for i in 0..n {
        if !is_fixed[i] {
            uv[i] = cen;
        }
    }
    // conjugate gradients on the free vertices, both coordinates at once (same matrix)
    let free: Vec<usize> = (0..n).filter(|&i| !is_fixed[i]).collect();
    if free.is_empty() {
        return (verts, tris, uv);
    }
    let mut fid = vec![usize::MAX; n];
    for (k, &i) in free.iter().enumerate() {
        fid[i] = k;
    }
    let nfree = free.len();
    let diag: Vec<f64> = free.iter().map(|&i| nb[i].iter().map(|x| x.1).sum::<f64>()).collect();
    let apply = |x: &[[f64; 2]], y: &mut [[f64; 2]]| {
        for (k, &i) in free.iter().enumerate() {
            let mut s = [diag[k] * x[k][0], diag[k] * x[k][1]];
            for &(j, c) in &nb[i] {
                if fid[j] != usize::MAX {
                    s[0] -= c * x[fid[j]][0];
                    s[1] -= c * x[fid[j]][1];
                }
            }
            y[k] = s;
        }
    };
    let mut b = vec![[0.0; 2]; nfree];
    for (k, &i) in free.iter().enumerate() {
        for &(j, c) in &nb[i] {
            if is_fixed[j] {
                b[k][0] += c * uv[j][0];
                b[k][1] += c * uv[j][1];
            }
        }
    }
    let mut x: Vec<[f64; 2]> = free.iter().map(|&i| uv[i]).collect();
    let mut ax = vec![[0.0; 2]; nfree];
    apply(&x, &mut ax);
    let mut r: Vec<[f64; 2]> = (0..nfree).map(|k| [b[k][0] - ax[k][0], b[k][1] - ax[k][1]]).collect();
    let mut z: Vec<[f64; 2]> = (0..nfree).map(|k| [r[k][0] / diag[k], r[k][1] / diag[k]]).collect();
    let mut p = z.clone();
    let dot2 = |a: &[[f64; 2]], b: &[[f64; 2]], c: usize| -> f64 { a.iter().zip(b).map(|(u, v)| u[c] * v[c]).sum() };
    let bn = (dot2(&b, &b, 0) + dot2(&b, &b, 1)).sqrt().max(1e-30);
    let mut rz = [dot2(&r, &z, 0), dot2(&r, &z, 1)];
    let mut ap = vec![[0.0; 2]; nfree];
    for _ in 0..(4 * nfree + 200).min(20_000) {
        let rn = (dot2(&r, &r, 0) + dot2(&r, &r, 1)).sqrt();
        if rn <= 1e-12 * bn {
            break;
        }
        apply(&p, &mut ap);
        let pap = [dot2(&p, &ap, 0), dot2(&p, &ap, 1)];
        let alpha = [if pap[0].abs() > 1e-300 { rz[0] / pap[0] } else { 0.0 }, if pap[1].abs() > 1e-300 { rz[1] / pap[1] } else { 0.0 }];
        for k in 0..nfree {
            for c in 0..2 {
                x[k][c] += alpha[c] * p[k][c];
                r[k][c] -= alpha[c] * ap[k][c];
                z[k][c] = r[k][c] / diag[k];
            }
        }
        let rz_new = [dot2(&r, &z, 0), dot2(&r, &z, 1)];
        let beta = [if rz[0].abs() > 1e-300 { rz_new[0] / rz[0] } else { 0.0 }, if rz[1].abs() > 1e-300 { rz_new[1] / rz[1] } else { 0.0 }];
        for k in 0..nfree {
            for c in 0..2 {
                p[k][c] = z[k][c] + beta[c] * p[k][c];
            }
        }
        rz = rz_new;
    }
    for (k, &i) in free.iter().enumerate() {
        uv[i] = x[k];
    }
    (verts, tris, uv)
}

/// Point location in a UV triangulation (bucket grid).
struct Locator<'a> {
    tris: &'a [[usize; 3]],
    uv: &'a [[f64; 2]],
    lo: [f64; 2],
    cell: f64,
    nx: usize,
    ny: usize,
    buckets: Vec<Vec<usize>>,
}

impl<'a> Locator<'a> {
    fn new(tris: &'a [[usize; 3]], uv: &'a [[f64; 2]]) -> Self {
        let mut lo = [f64::INFINITY; 2];
        let mut hi = [f64::NEG_INFINITY; 2];
        for p in uv {
            for c in 0..2 {
                lo[c] = lo[c].min(p[c]);
                hi[c] = hi[c].max(p[c]);
            }
        }
        let ext = [(hi[0] - lo[0]).max(1e-12), (hi[1] - lo[1]).max(1e-12)];
        let nc = (tris.len() as f64).sqrt().ceil().max(1.0);
        let cell = (ext[0].max(ext[1]) / nc).max(1e-12);
        let nx = ((ext[0] / cell).ceil() as usize).max(1);
        let ny = ((ext[1] / cell).ceil() as usize).max(1);
        let mut buckets = vec![Vec::new(); nx * ny];
        for (t, tri) in tris.iter().enumerate() {
            let mut a = [f64::INFINITY; 2];
            let mut b = [f64::NEG_INFINITY; 2];
            for &i in tri {
                for c in 0..2 {
                    a[c] = a[c].min(uv[i][c]);
                    b[c] = b[c].max(uv[i][c]);
                }
            }
            let (x0, x1) = (((a[0] - lo[0]) / cell).floor().max(0.0) as usize, (((b[0] - lo[0]) / cell).floor() as usize).min(nx - 1));
            let (y0, y1) = (((a[1] - lo[1]) / cell).floor().max(0.0) as usize, (((b[1] - lo[1]) / cell).floor() as usize).min(ny - 1));
            for y in y0..=y1 {
                for x in x0..=x1 {
                    buckets[y * nx + x].push(t);
                }
            }
        }
        Locator { tris, uv, lo, cell, nx, ny, buckets }
    }

    fn bary(&self, t: usize, p: [f64; 2]) -> [f64; 3] {
        let [i, j, k] = self.tris[t];
        let (a, b, c) = (self.uv[i], self.uv[j], self.uv[k]);
        let det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
        if det.abs() < 1e-300 {
            return [-1.0, -1.0, -1.0];
        }
        let l1 = ((p[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (p[1] - a[1])) / det;
        let l2 = ((b[0] - a[0]) * (p[1] - a[1]) - (p[0] - a[0]) * (b[1] - a[1])) / det;
        [1.0 - l1 - l2, l1, l2]
    }

    /// (triangle, barycentrics, found inside)
    fn locate(&self, p: [f64; 2]) -> (usize, [f64; 3], bool) {
        let x = (((p[0] - self.lo[0]) / self.cell).floor().max(0.0) as usize).min(self.nx - 1);
        let y = (((p[1] - self.lo[1]) / self.cell).floor().max(0.0) as usize).min(self.ny - 1);
        let mut best = (0usize, [1.0, 0.0, 0.0], f64::NEG_INFINITY);
        for &t in &self.buckets[y * self.nx + x] {
            let l = self.bary(t, p);
            let mn = l[0].min(l[1]).min(l[2]);
            if mn >= -1e-9 {
                return (t, l, true);
            }
            if mn > best.2 {
                best = (t, l, mn);
            }
        }
        // fall back: all triangles
        for t in 0..self.tris.len() {
            let l = self.bary(t, p);
            let mn = l[0].min(l[1]).min(l[2]);
            if mn >= -1e-9 {
                return (t, l, true);
            }
            if mn > best.2 {
                best = (t, l, mn);
            }
        }
        let mut l = best.1;
        for v in &mut l {
            *v = v.max(0.0);
        }
        let s = (l[0] + l[1] + l[2]).max(1e-30);
        (best.0, [l[0] / s, l[1] / s, l[2] / s], false)
    }
}

/// Extract the quad mesh of all patches.
pub fn extract(m: &DynMesh, patches: &[Patch], ar: &Arcs, q: &Quant) -> Result<Extracted, String> {
    let mut out = Out { pos: Vec::new(), flags: Vec::new(), faces: Vec::new() };
    let mut node_id: HashMap<u32, u32> = HashMap::new();
    let mut nodes: Vec<u32> = ar.nodes.iter().copied().collect();
    nodes.sort_unstable();
    // zero arcs (T-mesh collapse) merge their end nodes into one vertex
    let mut parent: HashMap<u32, u32> = nodes.iter().map(|&v| (v, v)).collect();
    fn find(p: &mut HashMap<u32, u32>, mut x: u32) -> u32 {
        while p[&x] != x {
            let up = p[&p[&x]];
            p.insert(x, up);
            x = up;
        }
        x
    }
    for (a, arc) in ar.arcs.iter().enumerate() {
        if q.arc_n[a] == 0 {
            let (s0, s1) = (*arc.verts.first().unwrap(), *arc.verts.last().unwrap());
            if parent.contains_key(&s0) && parent.contains_key(&s1) {
                let (x, y) = (find(&mut parent, s0), find(&mut parent, s1));
                if x != y {
                    parent.insert(x.max(y), x.min(y));
                }
            }
        }
    }
    let mut class_id: HashMap<u32, u32> = HashMap::new();
    for v in nodes {
        let r = find(&mut parent, v);
        // a node keeps its place (flag 2); a merged class sits at its representative node
        let id = *class_id.entry(r).or_insert_with(|| out.add(m.pos[r as usize], 2));
        node_id.insert(v, id);
    }
    // arc points (forward order, endpoints included)
    let mut arc_pts: Vec<Vec<u32>> = Vec::with_capacity(ar.arcs.len());
    let mut arc_cum: Vec<Vec<f64>> = Vec::with_capacity(ar.arcs.len());
    for (a, arc) in ar.arcs.iter().enumerate() {
        let n = q.arc_n[a];
        let cum = cumlen(m, &arc.verts);
        let mut pts = Vec::with_capacity(n + 1);
        let first = *arc.verts.first().unwrap();
        let last = *arc.verts.last().unwrap();
        pts.push(*node_id.get(&first).ok_or("arc start is no node")?);
        for k in 1..n {
            let p = polyline_at(m, &arc.verts, &cum, k as f64 / n as f64);
            pts.push(out.add(p, if arc.feature { 1 } else { 0 }));
        }
        let end = *node_id.get(&last).ok_or("arc end is no node")?;
        if n > 0 {
            pts.push(end);
        } else if end != pts[0] {
            return Err("zero arc between unmerged nodes".into());
        }
        arc_pts.push(pts);
        arc_cum.push(cum);
    }
    let mut unlocated = 0;
    for (pi, p) in patches.iter().enumerate() {
        let ns = p.sides.len();
        // side point ids and side lengths (counts)
        let mut side_ids: Vec<Vec<u32>> = Vec::with_capacity(ns);
        let mut side_n: Vec<usize> = Vec::with_capacity(ns);
        for s in &p.sides {
            let mut ids: Vec<u32> = Vec::new();
            for &(a, fwd) in &s.arcs {
                let mut pts = arc_pts[a].clone();
                if !fwd {
                    pts.reverse();
                }
                if !ids.is_empty() {
                    pts.remove(0);
                }
                ids.extend(pts);
            }
            side_n.push(ids.len() - 1);
            side_ids.push(ids);
        }
        // boundary UVs of the mesh vertices on the loop
        let corner_uv: Vec<[f64; 2]> = if ns == 4 {
            let (u, v) = (side_n[0] as f64, side_n[1] as f64);
            vec![[0.0, 0.0], [u, 0.0], [u, v], [0.0, v]]
        } else {
            (0..ns).map(|i| {
                let a = std::f64::consts::TAU * i as f64 / ns as f64;
                [a.cos(), a.sin()]
            }).collect()
        };
        let side_point_uv = |i: usize, t: f64| -> [f64; 2] {
            let (a, b) = (corner_uv[i], corner_uv[(i + 1) % ns]);
            let f = if side_n[i] > 0 { t / side_n[i] as f64 } else { 0.0 };
            [a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])]
        };
        let fset: std::collections::HashSet<u32> = p.faces.iter().copied().collect();
        let (wedge, wv) = crate::layout::corner_wedges(m, &p.faces, &fset);
        let nb = p.boundary.len();
        let mut fixed: HashMap<usize, [f64; 2]> = HashMap::new();
        let mut lpos = 0usize;
        for (i, s) in p.sides.iter().enumerate() {
            let mut base = 0.0;
            for &(a, fwd) in &s.arcs {
                let arc = &ar.arcs[a];
                let cum = &arc_cum[a];
                let total = cum.last().copied().unwrap_or(0.0).max(1e-30);
                let n = q.arc_n[a] as f64;
                let k = arc.verts.len();
                for j in 0..k - 1 {
                    let (v, frac) = if fwd { (arc.verts[j], cum[j] / total) } else { (arc.verts[k - 1 - j], 1.0 - cum[k - 1 - j] / total) };
                    let bpos = (lpos + j) % nb;
                    debug_assert_eq!(p.boundary[bpos], v);
                    let next = p.boundary[(bpos + 1) % nb];
                    let f = *m.he.get(&(v, next)).ok_or("boundary half-edge without face")?;
                    let w = *wedge.get(&(f, v)).ok_or("boundary corner outside the patch")?;
                    fixed.entry(w).or_insert_with(|| side_point_uv(i, base + frac * n));
                }
                lpos += k - 1;
                base += n;
            }
        }
        let (lv, lt, uv) = embed(m, &p.faces, &wedge, &wv, &fixed);
        let loc = Locator::new(&lt, &uv);
        let mut lift = |pt: [f64; 2], out: &mut Out| -> u32 {
            let (t, l, ok) = loc.locate(pt);
            if !ok {
                unlocated += 1;
            }
            let tri = lt[t];
            let mut x = [0.0; 3];
            for k in 0..3 {
                x = add(x, scale(m.pos[lv[tri[k]] as usize], l[k]));
            }
            out.add(x, 0)
        };
        if ns == 4 {
            let (u, v) = (side_n[0], side_n[1]);
            if side_n[2] != u || side_n[3] != v {
                return Err(format!("patch {pi}: opposite sides differ"));
            }
            let mut id = vec![vec![u32::MAX; v + 1]; u + 1];
            for i in 0..=u {
                id[i][0] = side_ids[0][i];
                id[i][v] = side_ids[2][u - i];
            }
            for j in 0..=v {
                id[u][j] = side_ids[1][j];
                id[0][j] = side_ids[3][v - j];
            }
            for i in 1..u {
                for j in 1..v {
                    id[i][j] = lift([i as f64, j as f64], &mut out);
                }
            }
            for i in 0..u {
                for j in 0..v {
                    out.faces.push(vec![id[i][j], id[i + 1][j], id[i + 1][j + 1], id[i][j + 1]]);
                }
            }
        } else {
            let sg = &q.patch_n[pi];
            // split points m_i on side i at sigma_{i-1} from corner i
            let mi: Vec<usize> = (0..ns).map(|i| sg[(i + ns - 1) % ns]).collect();
            let o_uv = [0.0, 0.0];
            let o_id = lift(o_uv, &mut out);
            // spokes m_i -> O with sigma_i segments
            let mut spoke: Vec<Vec<u32>> = Vec::with_capacity(ns);
            for i in 0..ns {
                let s = sg[i];
                let m_uv = side_point_uv(i, mi[i] as f64);
                let mut ids = vec![side_ids[i][mi[i]]];
                for k in 1..s {
                    let f = k as f64 / s as f64;
                    ids.push(lift([m_uv[0] + f * (o_uv[0] - m_uv[0]), m_uv[1] + f * (o_uv[1] - m_uv[1])], &mut out));
                }
                ids.push(o_id);
                spoke.push(ids);
            }
            for i in 0..ns {
                let ip = (i + ns - 1) % ns;
                let (su, sv) = (sg[ip], sg[i]); // s along side i, t toward side i - 1
                let c = corner_uv[i];
                let m_i = side_point_uv(i, mi[i] as f64);
                let m_p = side_point_uv(ip, mi[ip] as f64);
                let mut id = vec![vec![u32::MAX; sv + 1]; su + 1];
                for s in 0..=su {
                    id[s][0] = side_ids[i][s];
                    id[s][sv] = spoke[ip][s];
                }
                for t in 0..=sv {
                    id[0][t] = side_ids[ip][side_n[ip] - t];
                    id[su][t] = spoke[i][t];
                }
                for s in 1..su {
                    for t in 1..sv {
                        let (a, b) = (s as f64 / su as f64, t as f64 / sv as f64);
                        let w = [(1.0 - a) * (1.0 - b), a * (1.0 - b), a * b, (1.0 - a) * b];
                        let pt = [
                            w[0] * c[0] + w[1] * m_i[0] + w[2] * o_uv[0] + w[3] * m_p[0],
                            w[0] * c[1] + w[1] * m_i[1] + w[2] * o_uv[1] + w[3] * m_p[1],
                        ];
                        id[s][t] = lift(pt, &mut out);
                    }
                }
                for s in 0..su {
                    for t in 0..sv {
                        out.faces.push(vec![id[s][t], id[s + 1][t], id[s + 1][t + 1], id[s][t + 1]]);
                    }
                }
            }
        }
    }
    Ok(Extracted { pm: PolyMesh { positions: out.pos, faces: out.faces }, flags: out.flags, unlocated })
}
