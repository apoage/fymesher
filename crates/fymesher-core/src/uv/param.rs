//! Stage 2: per-chart parameterisation.
//!
//! - LSCM, Lévy, Petitjean, Ray, Maillot 2002 "Least squares conformal maps for automatic texture atlas
//!   generation": per triangle the complex residual `sum_j W_j U_j / sqrt(2A)` in the triangle's own frame, two
//!   vertices pinned, normal equations solved by sparse Cholesky (`faer`, already a dependency).
//! - Tutte / Floater: Tutte 1963 "How to draw a graph", Floater 1997 "Parametrization and smooth approximation of
//!   surface triangulations": border on a circle by arc length, uniform weights; a valid embedding (no flipped
//!   triangle) of a disk; used as the start when LSCM flips.
//! - ARAP local/global, Liu, Zhang, Xu, Gotsman, Gortler 2008 "A local/global approach to mesh parameterization",
//!   with an injective line search in the style of Smith and Schaefer 2015 "Bijective parameterization with free
//!   boundaries" (largest step before any triangle's signed area reaches zero, times 0.8), so a flip-free start stays
//!   flip-free; the border is free.
//! - Stretch: Sander, Snyder, Gortler, Hoppe 2001 "Texture mapping progressive meshes" (L2 and Linf).

use super::topo::{Topo, NONE};
use crate::math::{cross, dot, norm, scale, sub};
use faer::sparse::{SparseColMat, Triplet};

pub(crate) type P2 = [f64; 2];

/// One chart in local indexing.
pub(crate) struct ChartMesh {
    pub faces: Vec<u32>,
    /// welded vertex id per local vertex
    pub verts: Vec<u32>,
    pub tris: Vec<[u32; 3]>,
    /// per triangle: local 2D frame (x1, x2, y2): p0 = (0,0), p1 = (x1, 0), p2 = (x2, y2), y2 >= 0
    pub frame: Vec<[f64; 3]>,
    pub area3: Vec<f64>,
}

impl ChartMesh {
    pub fn new(t: &Topo, faces: &[u32]) -> ChartMesh {
        let mut verts: Vec<u32> = faces.iter().flat_map(|&f| t.vid[f as usize]).collect();
        verts.sort_unstable();
        verts.dedup();
        let li = |v: u32| verts.binary_search(&v).expect("vertex of the chart") as u32;
        let tris: Vec<[u32; 3]> = faces.iter().map(|&f| t.vid[f as usize].map(li)).collect();
        let mut frame = Vec::with_capacity(faces.len());
        let mut area3 = Vec::with_capacity(faces.len());
        for &f in faces {
            let [a, b, c] = t.vid[f as usize].map(|v| t.pos[v as usize]);
            let e1 = sub(b, a);
            let e2 = sub(c, a);
            let x1 = norm(e1);
            let (x2, y2) = if x1 > 0.0 {
                let u = scale(e1, 1.0 / x1);
                (dot(e2, u), norm(cross(u, e2)))
            } else {
                (norm(e2), 0.0)
            };
            frame.push([x1, x2, y2]);
            area3.push(0.5 * x1 * y2);
        }
        ChartMesh { faces: faces.to_vec(), verts, tris, frame, area3 }
    }

    pub fn nv(&self) -> usize {
        self.verts.len()
    }

    pub fn total_area(&self) -> f64 {
        self.area3.iter().sum()
    }
}

/// Signed UV area of triangle `i`.
pub(crate) fn uv_area(uv: &[P2], t: &[u32; 3]) -> f64 {
    let [a, b, c] = t.map(|v| uv[v as usize]);
    0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))
}

/// Factor once, solve many: sparse SPD matrix given as lower-triangle triplets.
struct Spd {
    llt: crate::spd::Llt,
    n: usize,
}

impl Spd {
    fn new(n: usize, mut e: Vec<(usize, usize, f64)>) -> Option<Spd> {
        e.sort_unstable_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(&b.0)));
        let mut trips = Vec::with_capacity(e.len());
        let mut i = 0;
        while i < e.len() {
            let (r, c, mut s) = e[i];
            i += 1;
            while i < e.len() && e[i].0 == r && e[i].1 == c {
                s += e[i].2;
                i += 1;
            }
            if r == c || s != 0.0 {
                trips.push(Triplet::new(r, c, s));
            }
        }
        let k = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &trips).ok()?;
        let llt = crate::spd::Llt::new(k.as_ref()).ok()?;
        Some(Spd { llt, n })
    }

    fn solve(&self, b: &[f64]) -> Option<Vec<f64>> {
        let mut rhs = faer::Mat::<f64>::zeros(self.n, 1);
        for (i, &v) in b.iter().enumerate() {
            rhs[(i, 0)] = v;
        }
        let mut x = rhs;
        self.llt.solve_in_place(&mut x);
        let out: Vec<f64> = (0..self.n).map(|i| x[(i, 0)]).collect();
        out.iter().all(|v| v.is_finite()).then_some(out)
    }
}

/// Uniform-Laplacian regulariser edges (each chart edge once) so a vertex that only touches degenerate triangles
/// still has a determined position.
fn chart_edges(cm: &ChartMesh) -> Vec<(u32, u32)> {
    let mut e: Vec<(u32, u32)> = cm.tris.iter().flat_map(|t| (0..3).map(move |k| (t[k].min(t[(k + 1) % 3]), t[k].max(t[(k + 1) % 3])))).filter(|e| e.0 != e.1).collect();
    e.sort_unstable();
    e.dedup();
    e
}

/// LSCM. None when the system is singular.
pub(crate) fn lscm(t: &Topo, cm: &ChartMesh) -> Option<Vec<P2>> {
    let nv = cm.nv();
    if nv < 3 {
        return None;
    }
    // pins: double sweep for a far-apart vertex pair
    let p = |i: usize| t.pos[cm.verts[i] as usize];
    let far_from = |s: usize| -> usize {
        let mut best = (0usize, -1.0f64);
        for i in 0..nv {
            let d = crate::math::dist2(p(i), p(s));
            if d > best.1 {
                best = (i, d);
            }
        }
        best.0
    };
    let a = far_from(0);
    let b = far_from(a);
    if a == b {
        return None;
    }
    let dab = crate::math::dist(p(a), p(b));
    if dab <= 0.0 {
        return None;
    }
    // variable index of vertex i: 2*free(i) (u) and +1 (v); pinned vertices: NONE
    let mut free = vec![NONE; nv];
    let mut nfree = 0u32;
    for (i, fr) in free.iter_mut().enumerate() {
        if i != a && i != b {
            *fr = nfree;
            nfree += 1;
        }
    }
    let pin = |i: usize| -> P2 {
        if i == a {
            [0.0, 0.0]
        } else {
            [dab, 0.0]
        }
    };
    let n = 2 * nfree as usize;
    let mut ent: Vec<(usize, usize, f64)> = Vec::with_capacity(cm.tris.len() * 21);
    let mut rhs = vec![0.0; n];
    let mut diag_sum = 0.0;
    for (ti, tr) in cm.tris.iter().enumerate() {
        let [x1, x2, y2] = cm.frame[ti];
        let d = x1 * y2; // 2A
        if !(d > 0.0) || !d.is_finite() {
            continue;
        }
        let s = 1.0 / d.sqrt();
        // W_j = z_{j+2} - z_{j+1}, z0 = 0, z1 = (x1, 0), z2 = (x2, y2)
        let z = [[0.0, 0.0], [x1, 0.0], [x2, y2]];
        let w: [P2; 3] = std::array::from_fn(|j| {
            let (zp, zq) = (z[(j + 2) % 3], z[(j + 1) % 3]);
            [(zp[0] - zq[0]) * s, (zp[1] - zq[1]) * s]
        });
        // two real rows over (u_j, v_j): Re: a u - b v; Im: b u + a v
        for row in 0..2 {
            let mut coef: Vec<(u32, u8, f64)> = Vec::with_capacity(6); // (vertex, comp, value)
            for j in 0..3 {
                let (wa, wb) = (w[j][0], w[j][1]);
                let (cu, cv) = if row == 0 { (wa, -wb) } else { (wb, wa) };
                coef.push((tr[j], 0, cu));
                coef.push((tr[j], 1, cv));
            }
            // constant part from pinned values
            let mut c0 = 0.0;
            for &(v, comp, val) in &coef {
                if free[v as usize] == NONE {
                    c0 += val * pin(v as usize)[comp as usize];
                }
            }
            for &(vi, ci, ai) in &coef {
                if free[vi as usize] == NONE {
                    continue;
                }
                let r = 2 * free[vi as usize] as usize + ci as usize;
                rhs[r] -= ai * c0;
                for &(vj, cj, aj) in &coef {
                    if free[vj as usize] == NONE {
                        continue;
                    }
                    let c = 2 * free[vj as usize] as usize + cj as usize;
                    if r >= c {
                        ent.push((r, c, ai * aj));
                        if r == c {
                            diag_sum += ai * aj;
                        }
                    }
                }
            }
        }
    }
    if n == 0 {
        return Some((0..nv).map(pin).collect());
    }
    let eps = 1e-9 * (diag_sum / n as f64).max(1e-300);
    for (i, j) in chart_edges(cm) {
        for comp in 0..2 {
            let (fi, fj) = (free[i as usize], free[j as usize]);
            match (fi != NONE, fj != NONE) {
                (true, true) => {
                    let (r, c) = (2 * fi as usize + comp, 2 * fj as usize + comp);
                    ent.push((r, r, eps));
                    ent.push((c, c, eps));
                    ent.push((r.max(c), r.min(c), -eps));
                }
                (true, false) => {
                    let r = 2 * fi as usize + comp;
                    ent.push((r, r, eps));
                    rhs[r] += eps * pin(j as usize)[comp];
                }
                (false, true) => {
                    let r = 2 * fj as usize + comp;
                    ent.push((r, r, eps));
                    rhs[r] += eps * pin(i as usize)[comp];
                }
                _ => {}
            }
        }
    }
    let x = Spd::new(n, ent)?.solve(&rhs)?;
    Some(
        (0..nv)
            .map(|i| if free[i] == NONE { pin(i) } else { [x[2 * free[i] as usize], x[2 * free[i] as usize + 1]] })
            .collect(),
    )
}

/// FYM-UV8b: LSCM with any set of pinned vertices (`pins[i] = Some(uv)`), solved only for the free ones: the band
/// re-flatten of Sander et al. 2003 (section 4: after a boundary move only the faces that changed chart are
/// re-parameterised, the rest of the chart keeps its map). Rows come only from triangles with a free vertex.
/// None when nothing is pinned, nothing is free, or the system is singular. The same LSCM rows and uniform
/// regulariser as [`lscm`] (which stays the default path, untouched).
pub(crate) fn lscm_pinned(cm: &ChartMesh, pins: &[Option<P2>]) -> Option<Vec<P2>> {
    let nv = cm.nv();
    if pins.len() != nv || pins.iter().all(|p| p.is_none()) {
        return None;
    }
    let mut free = vec![NONE; nv];
    let mut nfree = 0u32;
    for (i, fr) in free.iter_mut().enumerate() {
        if pins[i].is_none() {
            *fr = nfree;
            nfree += 1;
        }
    }
    if nfree == 0 {
        return None;
    }
    let pin = |i: usize| -> P2 { pins[i].unwrap_or([0.0, 0.0]) };
    let n = 2 * nfree as usize;
    let mut ent: Vec<(usize, usize, f64)> = Vec::new();
    let mut rhs = vec![0.0; n];
    let mut diag_sum = 0.0;
    for (ti, tr) in cm.tris.iter().enumerate() {
        if tr.iter().all(|&v| free[v as usize] == NONE) {
            continue;
        }
        let [x1, x2, y2] = cm.frame[ti];
        let d = x1 * y2;
        if !(d > 0.0) || !d.is_finite() {
            continue;
        }
        let s = 1.0 / d.sqrt();
        let z = [[0.0, 0.0], [x1, 0.0], [x2, y2]];
        let w: [P2; 3] = std::array::from_fn(|j| {
            let (zp, zq) = (z[(j + 2) % 3], z[(j + 1) % 3]);
            [(zp[0] - zq[0]) * s, (zp[1] - zq[1]) * s]
        });
        for row in 0..2 {
            let mut coef: [(u32, u8, f64); 6] = [(0, 0, 0.0); 6];
            for j in 0..3 {
                let (wa, wb) = (w[j][0], w[j][1]);
                let (cu, cv) = if row == 0 { (wa, -wb) } else { (wb, wa) };
                coef[2 * j] = (tr[j], 0, cu);
                coef[2 * j + 1] = (tr[j], 1, cv);
            }
            let mut c0 = 0.0;
            for &(v, comp, val) in &coef {
                if free[v as usize] == NONE {
                    c0 += val * pin(v as usize)[comp as usize];
                }
            }
            for &(vi, ci, ai) in &coef {
                if free[vi as usize] == NONE {
                    continue;
                }
                let r = 2 * free[vi as usize] as usize + ci as usize;
                rhs[r] -= ai * c0;
                for &(vj, cj, aj) in &coef {
                    if free[vj as usize] == NONE {
                        continue;
                    }
                    let c = 2 * free[vj as usize] as usize + cj as usize;
                    if r >= c {
                        ent.push((r, c, ai * aj));
                        if r == c {
                            diag_sum += ai * aj;
                        }
                    }
                }
            }
        }
    }
    let eps = 1e-9 * (diag_sum / n as f64).max(1e-300);
    for (i, j) in chart_edges(cm) {
        for comp in 0..2 {
            let (fi, fj) = (free[i as usize], free[j as usize]);
            match (fi != NONE, fj != NONE) {
                (true, true) => {
                    let (r, c) = (2 * fi as usize + comp, 2 * fj as usize + comp);
                    ent.push((r, r, eps));
                    ent.push((c, c, eps));
                    ent.push((r.max(c), r.min(c), -eps));
                }
                (true, false) => {
                    let r = 2 * fi as usize + comp;
                    ent.push((r, r, eps));
                    rhs[r] += eps * pin(j as usize)[comp];
                }
                (false, true) => {
                    let r = 2 * fj as usize + comp;
                    ent.push((r, r, eps));
                    rhs[r] += eps * pin(i as usize)[comp];
                }
                _ => {}
            }
        }
    }
    let x = Spd::new(n, ent)?.solve(&rhs)?;
    Some((0..nv).map(|i| if free[i] == NONE { pin(i) } else { [x[2 * free[i] as usize], x[2 * free[i] as usize + 1]] }).collect())
}

/// The single border loop of a disk chart (local vertex ids, in face orientation = counter-clockwise).
pub(crate) fn border_loop(cm: &ChartMesh, t: &Topo) -> Option<Vec<u32>> {
    let mut inset = std::collections::HashSet::with_capacity(cm.faces.len());
    for &f in &cm.faces {
        inset.insert(f);
    }
    let mut next = vec![NONE; cm.nv()];
    let mut count = 0usize;
    for (ti, &f) in cm.faces.iter().enumerate() {
        for k in 0..3 {
            let nb = t.adj[f as usize][k];
            if nb == NONE || !inset.contains(&nb) {
                let (a, b) = (cm.tris[ti][k], cm.tris[ti][(k + 1) % 3]);
                if next[a as usize] != NONE {
                    return None; // two border edges leave one vertex: not a disk
                }
                next[a as usize] = b;
                count += 1;
            }
        }
    }
    let start = next.iter().position(|&x| x != NONE)?;
    let mut lp = vec![start as u32];
    let mut cur = next[start];
    while cur as usize != start {
        if cur == NONE || lp.len() > count {
            return None;
        }
        lp.push(cur);
        cur = next[cur as usize];
    }
    (lp.len() == count && count >= 3).then_some(lp)
}

/// Tutte embedding with the border on a circle (arc-length spacing, floored so no two border vertices coincide).
pub(crate) fn tutte(t: &Topo, cm: &ChartMesh) -> Option<Vec<P2>> {
    let lp = border_loop(cm, t)?;
    tutte_on(t, cm, lp)
}

/// FYM-UV6: the border loop of a chart in its own local ids (a chart with slits from [`chart_with_seams`]): border
/// edges = local edges used by one triangle, in triangle orientation; None unless they form exactly one loop.
pub(crate) fn local_border_loop(cm: &ChartMesh) -> Option<Vec<u32>> {
    if !local_disk(cm) {
        return None;
    }
    let mut e: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(3 * cm.tris.len());
    for t in &cm.tris {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            e.push((a.min(b), a.max(b), a, b));
        }
    }
    e.sort_unstable();
    let mut next = vec![NONE; cm.nv()];
    let mut i = 0;
    while i < e.len() {
        let mut j = i;
        while j < e.len() && (e[j].0, e[j].1) == (e[i].0, e[i].1) {
            j += 1;
        }
        if j - i == 1 {
            next[e[i].2 as usize] = e[i].3;
        }
        i = j;
    }
    let start = next.iter().position(|&x| x != NONE)?;
    let mut lp = vec![start as u32];
    let mut cur = next[start];
    while cur as usize != start {
        if cur == NONE || lp.len() > cm.nv() {
            return None;
        }
        lp.push(cur);
        cur = next[cur as usize];
    }
    Some(lp)
}

/// FYM-UV6: Tutte embedding of a chart with slits (border loop from [`local_border_loop`]).
pub(crate) fn tutte_local(t: &Topo, cm: &ChartMesh) -> Option<Vec<P2>> {
    let lp = local_border_loop(cm)?;
    tutte_on(t, cm, lp)
}

fn tutte_on(t: &Topo, cm: &ChartMesh, lp: Vec<u32>) -> Option<Vec<P2>> {
    let nv = cm.nv();
    let p = |i: u32| t.pos[cm.verts[i as usize] as usize];
    let nb = lp.len();
    let mut seg: Vec<f64> = (0..nb).map(|k| crate::math::dist(p(lp[k]), p(lp[(k + 1) % nb]))).collect();
    let tot: f64 = seg.iter().sum();
    let floor = 0.05 * tot.max(1e-300) / nb as f64;
    seg.iter_mut().for_each(|s| *s = s.max(floor));
    let tot: f64 = seg.iter().sum();
    let r = (cm.total_area().max(1e-300) / std::f64::consts::PI).sqrt();
    let mut uv = vec![[0.0, 0.0]; nv];
    let mut on_border = vec![false; nv];
    let mut acc = 0.0;
    for k in 0..nb {
        let th = 2.0 * std::f64::consts::PI * acc / tot;
        uv[lp[k] as usize] = [r * th.cos(), r * th.sin()];
        on_border[lp[k] as usize] = true;
        acc += seg[k];
    }
    let mut idx = vec![NONE; nv];
    let mut n = 0usize;
    for i in 0..nv {
        if !on_border[i] {
            idx[i] = n as u32;
            n += 1;
        }
    }
    if n == 0 {
        return Some(uv);
    }
    let mut ent = Vec::new();
    let mut rhs = vec![0.0; 2 * n];
    let mut diag = vec![0.0; n];
    for (i, j) in chart_edges(cm) {
        let (ii, jj) = (idx[i as usize], idx[j as usize]);
        if ii != NONE {
            diag[ii as usize] += 1.0;
        }
        if jj != NONE {
            diag[jj as usize] += 1.0;
        }
        match (ii != NONE, jj != NONE) {
            (true, true) => ent.push((ii.max(jj) as usize, ii.min(jj) as usize, -1.0)),
            (true, false) => {
                rhs[2 * ii as usize] += uv[j as usize][0];
                rhs[2 * ii as usize + 1] += uv[j as usize][1];
            }
            (false, true) => {
                rhs[2 * jj as usize] += uv[i as usize][0];
                rhs[2 * jj as usize + 1] += uv[i as usize][1];
            }
            _ => {}
        }
    }
    for (i, d) in diag.iter().enumerate() {
        ent.push((i, i, *d));
    }
    let k = Spd::new(n, ent)?;
    let bu: Vec<f64> = (0..n).map(|i| rhs[2 * i]).collect();
    let bv: Vec<f64> = (0..n).map(|i| rhs[2 * i + 1]).collect();
    let (xu, xv) = (k.solve(&bu)?, k.solve(&bv)?);
    for i in 0..nv {
        if idx[i] != NONE {
            uv[i] = [xu[idx[i] as usize], xv[idx[i] as usize]];
        }
    }
    Some(uv)
}

/// Per-triangle gradient coefficients: row k of the Jacobian = sum_j g[j][k] * value_j.
fn grads(fr: [f64; 3]) -> Option<[[f64; 2]; 3]> {
    let [x1, x2, y2] = fr;
    let det = x1 * y2;
    if !(det > 0.0) || !det.is_finite() {
        return None;
    }
    // E = [[x1, x2], [0, y2]] (columns e1, e2); Einv = 1/det [[y2, -x2], [0, x1]]
    let ei = [[y2 / det, -x2 / det], [0.0, x1 / det]];
    let g1 = [ei[0][0], ei[0][1]];
    let g2 = [ei[1][0], ei[1][1]];
    Some([[-(g1[0] + g2[0]), -(g1[1] + g2[1])], g1, g2])
}

fn jacobian(g: &[[f64; 2]; 3], tr: &[u32; 3], uv: &[P2]) -> [[f64; 2]; 2] {
    let mut j = [[0.0; 2]; 2];
    for (c, row) in j.iter_mut().enumerate() {
        for (k, x) in row.iter_mut().enumerate() {
            *x = (0..3).map(|v| g[v][k] * uv[tr[v] as usize][c]).sum();
        }
    }
    j
}

/// Smallest t in (0, 1] at which some triangle's signed area reaches zero along `x + t d` (inf when none).
fn max_step(cm: &ChartMesh, x: &[P2], d: &[P2]) -> f64 {
    let mut tmax = f64::INFINITY;
    for tr in &cm.tris {
        let [a, b, c] = tr.map(|v| v as usize);
        let (e1, e2) = ([x[b][0] - x[a][0], x[b][1] - x[a][1]], [x[c][0] - x[a][0], x[c][1] - x[a][1]]);
        let (f1, f2) = ([d[b][0] - d[a][0], d[b][1] - d[a][1]], [d[c][0] - d[a][0], d[c][1] - d[a][1]]);
        let c0 = e1[0] * e2[1] - e2[0] * e1[1];
        let c1 = e1[0] * f2[1] + f1[0] * e2[1] - e2[0] * f1[1] - f2[0] * e1[1];
        let c2 = f1[0] * f2[1] - f2[0] * f1[1];
        if c0 <= 0.0 {
            continue; // already degenerate (zero-area 3D triangle): not the line search's business
        }
        // smallest positive root of c2 t^2 + c1 t + c0
        let r = if c2.abs() < 1e-300 {
            if c1 < 0.0 {
                -c0 / c1
            } else {
                f64::INFINITY
            }
        } else {
            let disc = c1 * c1 - 4.0 * c2 * c0;
            if disc < 0.0 {
                f64::INFINITY
            } else {
                let sq = disc.sqrt();
                let q = -0.5 * (c1 + c1.signum() * sq);
                let (r1, r2) = (q / c2, if q != 0.0 { c0 / q } else { f64::INFINITY });
                [r1, r2].into_iter().filter(|r| *r > 0.0).fold(f64::INFINITY, f64::min)
            }
        };
        tmax = tmax.min(r);
    }
    tmax
}

/// FYM-UV8: ARAP charts with at least this many free vertices solve their u and v systems in parallel.
pub(crate) const ARAP_PAR_MIN_VERTS: usize = 2048;

/// ARAP local/global from a flip-free start, injective line search. Returns the refined map (flip-free when the
/// start was).
pub(crate) fn arap(cm: &ChartMesh, start: &[P2], iters: usize) -> Vec<P2> {
    let nv = cm.nv();
    let mut x = start.to_vec();
    if nv < 3 || iters == 0 {
        return x;
    }
    let gs: Vec<Option<[[f64; 2]; 3]>> = cm.frame.iter().map(|&f| grads(f)).collect();
    // global matrix (vertex 0 pinned)
    let n = nv - 1;
    let var = |i: u32| -> Option<usize> { (i != 0).then(|| i as usize - 1) };
    let mut ent = Vec::with_capacity(cm.tris.len() * 9);
    let mut dsum = 0.0;
    for (ti, tr) in cm.tris.iter().enumerate() {
        let Some(g) = gs[ti] else { continue };
        let a = cm.area3[ti];
        for p in 0..3 {
            for q in 0..3 {
                let (Some(r), Some(c)) = (var(tr[p]), var(tr[q])) else { continue };
                if r >= c {
                    let v = a * (g[p][0] * g[q][0] + g[p][1] * g[q][1]);
                    ent.push((r, c, v));
                    if r == c {
                        dsum += v;
                    }
                }
            }
        }
    }
    let eps = 1e-9 * (dsum / n.max(1) as f64).max(1e-300);
    // FYM-UV8: built once (it was rebuilt in every iteration)
    let edges = chart_edges(cm);
    for &(i, j) in &edges {
        match (var(i), var(j)) {
            (Some(r), Some(c)) => {
                ent.push((r, r, eps));
                ent.push((c, c, eps));
                ent.push((r.max(c), r.min(c), -eps));
            }
            (Some(r), None) | (None, Some(r)) => ent.push((r, r, eps)),
            _ => {}
        }
    }
    let Some(k) = Spd::new(n, ent) else { return x };
    for _ in 0..iters {
        // local step: closest rotation per triangle
        let mut bu = vec![0.0; n];
        let mut bv = vec![0.0; n];
        for (ti, tr) in cm.tris.iter().enumerate() {
            let Some(g) = gs[ti] else { continue };
            let j = jacobian(&g, tr, &x);
            let (c, s) = (j[0][0] + j[1][1], j[1][0] - j[0][1]);
            let l = (c * c + s * s).sqrt();
            let (c, s) = if l > 0.0 { (c / l, s / l) } else { (1.0, 0.0) };
            let rot = [[c, -s], [s, c]];
            let a = cm.area3[ti];
            for p in 0..3 {
                let Some(r) = var(tr[p]) else { continue };
                bu[r] += a * (g[p][0] * rot[0][0] + g[p][1] * rot[0][1]);
                bv[r] += a * (g[p][0] * rot[1][0] + g[p][1] * rot[1][1]);
            }
            // pinned vertex 0 contributes a constant to its neighbours' rows
            if let Some(p0) = (0..3).find(|&p| tr[p] == 0) {
                for p in 0..3 {
                    let Some(r) = var(tr[p]) else { continue };
                    let w = a * (g[p][0] * g[p0][0] + g[p][1] * g[p0][1]);
                    bu[r] -= w * x[0][0];
                    bv[r] -= w * x[0][1];
                }
            }
        }
        for &(i, j) in &edges {
            if i == 0 {
                if let Some(r) = var(j) {
                    bu[r] += eps * x[0][0];
                    bv[r] += eps * x[0][1];
                }
            } else if j == 0 {
                if let Some(r) = var(i) {
                    bu[r] += eps * x[0][0];
                    bv[r] += eps * x[0][1];
                }
            }
        }
        // FYM-UV8: the two independent solves run in parallel on large charts (same results; serial below the
        // size where a fork costs more than it saves)
        let (su, sv) = if n >= ARAP_PAR_MIN_VERTS { rayon::join(|| k.solve(&bu), || k.solve(&bv)) } else { (k.solve(&bu), k.solve(&bv)) };
        let (Some(su), Some(sv)) = (su, sv) else { break };
        let d: Vec<P2> = (0..nv).map(|i| if i == 0 { [0.0, 0.0] } else { [su[i - 1] - x[i][0], sv[i - 1] - x[i][1]] }).collect();
        let tm = max_step(cm, &x, &d);
        let mut step = if tm.is_finite() { (0.8 * tm).min(1.0) } else { 1.0 };
        let mut moved = false;
        for _ in 0..30 {
            let y: Vec<P2> = (0..nv).map(|i| [x[i][0] + step * d[i][0], x[i][1] + step * d[i][1]]).collect();
            let ok = cm.tris.iter().zip(&cm.area3).all(|(tr, &a3)| a3 <= 0.0 || uv_area(&y, tr) > 0.0);
            if ok {
                x = y;
                moved = true;
                break;
            }
            step *= 0.5;
        }
        if !moved || step < 1e-6 {
            break;
        }
    }
    x
}

/// Sander 2001 stretch of a chart map: (L2, Linf), with the map scaled so UV area = surface area.
pub(crate) fn stretch(cm: &ChartMesh, uv: &[P2]) -> (f64, f64) {
    let a3: f64 = cm.total_area();
    let auv: f64 = cm.tris.iter().map(|t| uv_area(uv, t).abs()).sum();
    if !(a3 > 0.0) || !(auv > 0.0) {
        return (1.0, 1.0);
    }
    let k = (auv / a3).sqrt(); // uv scale relative to the surface
    let (mut num, mut den, mut linf) = (0.0, 0.0, 1.0f64);
    for (ti, tr) in cm.tris.iter().enumerate() {
        let Some(g) = grads(cm.frame[ti]) else { continue };
        let j = jacobian(&g, tr, uv);
        // singular values of J / k (surface -> uv); stretch of uv -> surface = 1 / those
        let (a, b, c, d) = (j[0][0] / k, j[0][1] / k, j[1][0] / k, j[1][1] / k);
        let e = a * a + c * c;
        let f = a * b + c * d;
        let gg = b * b + d * d;
        let s1 = ((e + gg) / 2.0 + (((e - gg) / 2.0).powi(2) + f * f).sqrt()).max(0.0).sqrt();
        let s2 = ((e + gg) / 2.0 - (((e - gg) / 2.0).powi(2) + f * f).sqrt()).max(0.0).sqrt();
        let w = cm.area3[ti];
        if s2 <= 1e-300 {
            return (f64::INFINITY, f64::INFINITY);
        }
        let (big, small) = (1.0 / s2, 1.0 / s1);
        num += w * (big * big + small * small) / 2.0;
        den += w;
        linf = linf.max(big);
    }
    if den <= 0.0 {
        return (1.0, 1.0);
    }
    ((num / den).sqrt(), linf)
}

/// FYM-UV6: per-triangle Sander Linf stretch (the map scaled so UV area = surface area, as in [`stretch`]); a
/// degenerate frame gives 1, a collapsed triangle infinity.
pub(crate) fn tri_linf(cm: &ChartMesh, uv: &[P2]) -> Vec<f64> {
    let a3: f64 = cm.total_area();
    let auv: f64 = cm.tris.iter().map(|t| uv_area(uv, t).abs()).sum();
    let k = if a3 > 0.0 && auv > 0.0 { (auv / a3).sqrt() } else { 1.0 };
    cm.tris
        .iter()
        .enumerate()
        .map(|(ti, tr)| {
            let Some(g) = grads(cm.frame[ti]) else { return 1.0 };
            let j = jacobian(&g, tr, uv);
            let (a, b, c, d) = (j[0][0] / k, j[0][1] / k, j[1][0] / k, j[1][1] / k);
            let e = a * a + c * c;
            let f = a * b + c * d;
            let gg = b * b + d * d;
            let s2 = ((e + gg) / 2.0 - (((e - gg) / 2.0).powi(2) + f * f).sqrt()).max(0.0).sqrt();
            let s1 = ((e + gg) / 2.0 + (((e - gg) / 2.0).powi(2) + f * f).sqrt()).max(0.0).sqrt();
            if s2 <= 1e-300 {
                f64::INFINITY
            } else {
                // Linf of the inverse map, and its area-scaling counterpart (a triangle shrunk in UV is also stretched)
                (1.0 / s2).max(s1)
            }
        })
        .collect()
}

/// Scale a map so its UV area equals the surface area (no-op on zero area).
pub(crate) fn normalize_area(cm: &ChartMesh, uv: &mut [P2]) {
    let a3 = cm.total_area();
    let auv: f64 = cm.tris.iter().map(|t| uv_area(uv, t)).sum();
    if a3 > 0.0 && auv > 0.0 {
        let s = (a3 / auv).sqrt();
        uv.iter_mut().for_each(|p| *p = [p[0] * s, p[1] * s]);
    }
}

/// Isometric layout of a single triangle; a sliver (height below 1e-4 of its longest edge) is laid out exactly
/// collinear (zero area, never negative).
pub(crate) fn single(cm: &ChartMesh) -> Vec<P2> {
    let [x1, x2, y2] = cm.frame[0];
    let tr = cm.tris[0];
    let longest = x1.max(x2.abs()).max(((x2 - x1).powi(2) + y2 * y2).sqrt());
    let y = if y2 < 1e-4 * longest { 0.0 } else { y2 };
    let mut uv = vec![[0.0, 0.0]; cm.nv()];
    // repeated vertex ids keep one position (first corner wins)
    let corner = [[0.0, 0.0], [x1, 0.0], [x2, y]];
    let mut set = vec![false; cm.nv()];
    for k in 0..3 {
        let v = tr[k] as usize;
        if !set[v] {
            uv[v] = corner[k];
            set[v] = true;
        }
    }
    uv
}

/// FYM-UV4: a chart whose local vertices are split along `cut` edges (welded vertex pairs, sorted (lo, hi), the list
/// sorted): a local vertex is one fan of corners joined across the chart's interior, uncut edges (so a slit makes two
/// copies of the vertices on it, and a pinched vertex gets one copy per fan). Local ids in first-corner order.
pub(crate) fn chart_with_seams(t: &Topo, faces: &[u32], cut: &[(u32, u32)]) -> ChartMesh {
    let base = ChartMesh::new(t, faces);
    let n = faces.len();
    let mut uf: Vec<u32> = (0..3 * n as u32).collect();
    fn find(uf: &mut [u32], mut x: u32) -> u32 {
        while uf[x as usize] != x {
            uf[x as usize] = uf[uf[x as usize] as usize];
            x = uf[x as usize];
        }
        x
    }
    let pos = |g: u32| faces.binary_search(&g).ok();
    debug_assert!(faces.windows(2).all(|w| w[0] < w[1]), "chart faces sorted");
    for (i, &f) in faces.iter().enumerate() {
        for k in 0..3 {
            let g = t.adj[f as usize][k];
            if g == NONE || g <= f {
                continue;
            }
            let Some(j) = pos(g) else { continue };
            let (a, b) = (t.vid[f as usize][k], t.vid[f as usize][(k + 1) % 3]);
            if cut.binary_search(&(a.min(b), a.max(b))).is_ok() {
                continue;
            }
            let tg = t.vid[g as usize];
            let Some(kk) = (0..3).find(|&q| tg[q] == b && tg[(q + 1) % 3] == a) else { continue };
            for (x, y) in [(3 * i + k, 3 * j + (kk + 1) % 3), (3 * i + (k + 1) % 3, 3 * j + kk)] {
                let (rx, ry) = (find(&mut uf, x as u32), find(&mut uf, y as u32));
                if rx != ry {
                    uf[rx.max(ry) as usize] = rx.min(ry);
                }
            }
        }
    }
    let mut local = vec![NONE; 3 * n];
    let mut verts = Vec::new();
    let mut tris = Vec::with_capacity(n);
    for (i, &f) in faces.iter().enumerate() {
        let mut tr = [0u32; 3];
        for (c, slot) in tr.iter_mut().enumerate() {
            let r = find(&mut uf, (3 * i + c) as u32) as usize;
            if local[r] == NONE {
                local[r] = verts.len() as u32;
                verts.push(t.vid[f as usize][c]);
            }
            *slot = local[r];
        }
        tris.push(tr);
    }
    ChartMesh { faces: base.faces, verts, tris, frame: base.frame, area3: base.area3 }
}

/// FYM-UV4: true when a chart (in its own local vertex ids) is a topological disk: V - E + F = 1, every border vertex
/// starts exactly one border edge, and the border edges form one loop.
pub(crate) fn local_disk(cm: &ChartMesh) -> bool {
    let mut e: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(3 * cm.tris.len());
    for t in &cm.tris {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if a == b {
                return false;
            }
            e.push((a.min(b), a.max(b), a, b));
        }
    }
    e.sort_unstable();
    let mut n_e = 0usize;
    let mut next = vec![NONE; cm.nv()];
    let mut n_b = 0usize;
    let mut i = 0;
    while i < e.len() {
        let mut j = i;
        while j < e.len() && (e[j].0, e[j].1) == (e[i].0, e[i].1) {
            j += 1;
        }
        n_e += 1;
        match j - i {
            1 => {
                let (a, b) = (e[i].2, e[i].3);
                if next[a as usize] != NONE {
                    return false;
                }
                next[a as usize] = b;
                n_b += 1;
            }
            2 => {}
            _ => return false,
        }
        i = j;
    }
    if cm.nv() as i64 - n_e as i64 + cm.tris.len() as i64 != 1 || n_b < 3 {
        return false;
    }
    let Some(s) = next.iter().position(|&x| x != NONE) else { return false };
    let mut cur = next[s];
    let mut len = 1usize;
    while cur as usize != s {
        if cur == NONE || len > n_b {
            return false;
        }
        cur = next[cur as usize];
        len += 1;
    }
    len == n_b
}

/// FYM-UV4: isometric unrolling of a chart (in its local ids): breadth-first over triangles joined by interior local
/// edges, each new triangle placed rigidly (its own 3D frame, rotated and moved onto the shared edge), so an exactly
/// developable chart unfolds with stretch 1. Returns the map and the largest mismatch (relative to the mean edge
/// length) of a vertex reached twice; None when the chart is not edge-connected.
pub(crate) fn unroll(cm: &ChartMesh) -> Option<(Vec<P2>, f64)> {
    let n = cm.tris.len();
    if n == 0 {
        return None;
    }
    let mut e: Vec<((u32, u32), u32)> = Vec::with_capacity(3 * n);
    for (ti, t) in cm.tris.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            e.push(((a.min(b), a.max(b)), ti as u32));
        }
    }
    e.sort_unstable();
    let nbrs = |ti: usize, k: usize| -> Option<usize> {
        let t = cm.tris[ti];
        let key = (t[k].min(t[(k + 1) % 3]), t[k].max(t[(k + 1) % 3]));
        if key.0 == key.1 {
            return None; // a collapsed edge (repeated vertex id) joins nothing; two such triangles used to index out of range
        }
        let lo = e.partition_point(|x| x.0 < key);
        let mut other = None;
        let mut cnt = 0;
        for x in &e[lo..] {
            if x.0 != key {
                break;
            }
            cnt += 1;
            if x.1 as usize != ti {
                other = Some(x.1 as usize);
            }
        }
        if cnt == 2 {
            other
        } else {
            None
        }
    };
    let corner = |ti: usize| -> [P2; 3] {
        let [x1, x2, y2] = cm.frame[ti];
        [[0.0, 0.0], [x1, 0.0], [x2, y2]]
    };
    let mean_len = {
        let s: f64 = cm.frame.iter().map(|f| f[0]).sum();
        (s / n as f64).max(1e-300)
    };
    let start = (0..n).max_by(|&a, &b| cm.area3[a].total_cmp(&cm.area3[b]).then(b.cmp(&a)))?;
    let mut uv: Vec<Option<P2>> = vec![None; cm.nv()];
    let mut seen = vec![false; n];
    let c0 = corner(start);
    for (k, &c) in c0.iter().enumerate() {
        let v = cm.tris[start][k] as usize;
        if uv[v].is_none() {
            uv[v] = Some(c);
        }
    }
    seen[start] = true;
    let mut q = std::collections::VecDeque::from([start]);
    let mut err = 0.0f64;
    let mut visited = 1usize;
    while let Some(ti) = q.pop_front() {
        for k in 0..3 {
            let Some(u) = nbrs(ti, k) else { continue };
            if seen[u] {
                continue;
            }
            seen[u] = true;
            visited += 1;
            let tu = cm.tris[u];
            let (a, b) = (cm.tris[ti][k], cm.tris[ti][(k + 1) % 3]);
            let ia = (0..3).find(|&c| tu[c] == a)?;
            let ib = (0..3).find(|&c| tu[c] == b)?;
            let ic = 3 - ia - ib;
            let fu = corner(u);
            let (pa, pb) = (uv[a as usize]?, uv[b as usize]?);
            // rigid map of u's frame: fa -> pa direction (fb - fa) -> (pb - pa), centred on the edge midpoint
            let (dfx, dfy) = (fu[ib][0] - fu[ia][0], fu[ib][1] - fu[ia][1]);
            let (dpx, dpy) = (pb[0] - pa[0], pb[1] - pa[1]);
            let (lf, lp) = ((dfx * dfx + dfy * dfy).sqrt(), (dpx * dpx + dpy * dpy).sqrt());
            let (cs, sn) = if lf > 0.0 && lp > 0.0 {
                ((dfx * dpx + dfy * dpy) / (lf * lp), (dfx * dpy - dfy * dpx) / (lf * lp))
            } else {
                (1.0, 0.0)
            };
            let mf = [(fu[ia][0] + fu[ib][0]) / 2.0, (fu[ia][1] + fu[ib][1]) / 2.0];
            let mp = [(pa[0] + pb[0]) / 2.0, (pa[1] + pb[1]) / 2.0];
            let (x, y) = (fu[ic][0] - mf[0], fu[ic][1] - mf[1]);
            let pc = [mp[0] + cs * x - sn * y, mp[1] + sn * x + cs * y];
            let vc = tu[ic] as usize;
            match uv[vc] {
                Some(old) => err = err.max(((old[0] - pc[0]).powi(2) + (old[1] - pc[1]).powi(2)).sqrt() / mean_len),
                None => uv[vc] = Some(pc),
            }
            // the shared edge itself: a length mismatch means the chart is not flat along it
            err = err.max((lf - lp).abs() / mean_len);
            q.push_back(u);
        }
    }
    if visited != n {
        return None;
    }
    let uv: Option<Vec<P2>> = uv.into_iter().collect();
    uv.map(|u| (u, err))
}

#[cfg(test)]
mod polish11_tests {
    use super::*;

    /// Two triangles that share a collapsed edge (0,0): unroll used to compute corner index 3 and panic.
    #[test]
    fn unroll_collapsed_shared_edge_is_none_not_panic() {
        let cm = ChartMesh {
            faces: vec![0, 1],
            verts: vec![0, 1, 2],
            tris: vec![[0, 0, 1], [0, 0, 2]],
            frame: vec![[1.0, 0.5, 1.0], [1.0, 0.5, 1.0]],
            area3: vec![0.5, 0.5],
        };
        assert!(unroll(&cm).is_none());
    }
}
