//! FYM-UV4 item 1: developable charts (opt-in, `dev.on` / `fymesher uv --developable`).
//!
//! Sources (every step is a published method, nothing invented):
//! - Gaussian curvature as the angle defect `2 pi - sum of corner angles` at an interior vertex (Meyer, Desbrun,
//!   Schroeder, Barr 2003 "Discrete differential-geometry operators for triangulated 2-manifolds"); faces around a
//!   vertex with a defect above `defect_deg` stay out of developable charts, so every interior vertex of such a chart
//!   is flat (Yamauchi, Gumhold, Zayer, Seidel 2005 "Mesh segmentation driven by Gaussian curvature": charts of
//!   near-zero Gaussian curvature unfold with little stretch).
//! - Chart borders on feature edges (dihedral angle above `feature_deg`), as in the feature-based segmentation of Lévy,
//!   Petitjean, Ray, Maillot 2002 (LSCM paper, section 4): a seam never crosses a flat face.
//! - Classification of each chart's Gauss map (D-Charts, Julius, Kraevoy, Sheffer 2005 "D-Charts: quasi-developable
//!   mesh segmentation": a developable chart's normals lie on a cone around an axis; plane = cone angle 0, cylinder =
//!   90 degrees): plane when every normal is within `fit_deg` of the mean, else the axis is the smallest eigenvector of
//!   the normals' covariance and the chart is a cylinder / cone when every `n . axis` is within sin(`fit_deg`) of the
//!   mean (cylinder: mean ~ 0); else 'other developable'. Reported only; the unfolding does not depend on it.
//! - A chart that is not a disk (a tube, a ring) is made one by a cut graph: shortest edge paths joining its border
//!   loops (Gu, Gortler, Hoppe 2002 "Geometry images", section 3: cut along shortest paths until the surface is a disk;
//!   on a cylinder the shortest path between the two rims is a ruling, so the tube unrolls to a rectangle).
//! - Isometric unrolling ([`param::unroll`]): triangles placed rigidly across shared edges (exact for a flat chart);
//!   when the result is not inside the stretch bounds it is the start of the existing ARAP refinement (Liu et al. 2008).
//!   A chart that still fails (it overlaps itself, a spiral, a cone wider than a full turn) is split in two (the
//!   pipeline's Voronoi split) and retried twice, then given back to the default pipeline (LSCM / ARAP charts).

use super::param::{self, ChartMesh};
use super::topo::{Topo, NONE};
use super::{charts, valid, Solved, UvParams};
use crate::math::{dot, sub};
use rayon::prelude::*;

/// Developable-chart parameters (FYM-UV4).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DevParams {
    /// build developable charts first (the rest of the mesh goes through the default pipeline)
    pub on: bool,
    /// an edge between faces whose normals differ by more than this (degrees) is a feature edge = chart border
    pub feature_deg: f64,
    /// a vertex whose angle defect exceeds this (degrees) is curved; its faces stay out of developable charts
    pub defect_deg: f64,
    /// tolerance of the plane / cylinder / cone classification (degrees)
    pub fit_deg: f64,
    /// a developable region with fewer faces goes to the default pipeline
    pub min_faces: usize,
}

impl Default for DevParams {
    fn default() -> Self {
        DevParams { on: false, feature_deg: 30.0, defect_deg: 1.0, fit_deg: 3.0, min_faces: 2 }
    }
}

impl DevParams {
    pub(crate) fn validate(&self) -> Result<(), String> {
        for (n, v, hi) in [("dev.feature_deg", self.feature_deg, 180.0), ("dev.defect_deg", self.defect_deg, 360.0), ("dev.fit_deg", self.fit_deg, 90.0)] {
            if !(v.is_finite() && (0.0..=hi).contains(&v)) {
                return Err(format!("{n} {v} outside 0..={hi}"));
            }
        }
        Ok(())
    }
}

/// Counts for the report.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct DevReport {
    pub charts: usize,
    pub faces: usize,
    pub planes: usize,
    pub cylinders: usize,
    pub cones: usize,
    pub other: usize,
    /// charts unrolled exactly (no ARAP needed)
    pub exact: usize,
    /// cut edges added to make tubes / rings disks
    pub cut_edges: usize,
    /// regions (or parts) given back to the default pipeline
    pub fallback_regions: usize,
    /// faces around a curved interior vertex, left to the default pipeline
    pub curved_faces: usize,
}

pub(super) fn corner_angle(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let (u, v) = (sub(b, a), sub(c, a));
    let (lu, lv) = (dot(u, u).sqrt(), dot(v, v).sqrt());
    if !(lu > 0.0 && lv > 0.0) {
        return 0.0;
    }
    (dot(u, v) / (lu * lv)).clamp(-1.0, 1.0).acos()
}

/// 0 plane, 1 cylinder, 2 cone, 3 other.
fn classify(t: &Topo, faces: &[u32], fit_deg: f64) -> u8 {
    let mut m = [0.0; 3];
    let mut w = 0.0;
    for &f in faces {
        let (n, a) = (t.normal[f as usize], t.area[f as usize]);
        for d in 0..3 {
            m[d] += a * n[d];
        }
        w += a;
    }
    if !(w > 0.0) {
        return 3;
    }
    let mn = dot(m, m).sqrt();
    let cos_fit = fit_deg.to_radians().cos();
    if mn > 0.0 && faces.iter().all(|&f| t.area[f as usize] <= 0.0 || dot(t.normal[f as usize], m) / mn >= cos_fit) {
        return 0;
    }
    let mean = m.map(|x| x / w);
    let mut c = [[0.0; 3]; 3];
    for &f in faces {
        let d = sub(t.normal[f as usize], mean);
        let a = t.area[f as usize];
        for i in 0..3 {
            for j in 0..3 {
                c[i][j] += a * d[i] * d[j];
            }
        }
    }
    let (ev, vecs) = crate::prepass::sym_eigen(c);
    let k = (0..3).min_by(|&a, &b| ev[a].total_cmp(&ev[b])).unwrap_or(0);
    let axis = [vecs[0][k], vecs[1][k], vecs[2][k]];
    let ca = dot(mean, axis);
    let tol = fit_deg.to_radians().sin();
    if faces.iter().all(|&f| t.area[f as usize] <= 0.0 || (dot(t.normal[f as usize], axis) - ca).abs() <= tol) {
        if ca.abs() <= tol {
            1
        } else {
            2
        }
    } else {
        3
    }
}

/// Cut graph of a genus-0 region with several border loops: shortest interior edge paths joining every loop to the
/// first one (Gu, Gortler, Hoppe 2002). Sorted welded edge pairs; None when the region is closed or not genus 0.
fn cut_graph(t: &Topo, faces: &[u32], inset: &[bool]) -> Option<Vec<(u32, u32)>> {
    // edges of the region: interior (both faces in) and border
    let mut verts: Vec<u32> = faces.iter().flat_map(|&f| t.vid[f as usize]).collect();
    verts.sort_unstable();
    verts.dedup();
    let li = |v: u32| verts.binary_search(&v).expect("region vertex");
    let nv = verts.len();
    let mut inner: Vec<(u32, u32, f64)> = Vec::new();
    let mut border: Vec<(u32, u32)> = Vec::new();
    for &f in faces {
        for k in 0..3 {
            let (a, b) = (t.vid[f as usize][k], t.vid[f as usize][(k + 1) % 3]);
            let g = t.adj[f as usize][k];
            if g != NONE && inset[g as usize] {
                if f < g {
                    inner.push((a.min(b), a.max(b), t.elen[f as usize][k]));
                }
            } else {
                border.push((a, b));
            }
        }
    }
    if border.is_empty() {
        return None;
    }
    // loops: union-find over border edges
    let mut uf: Vec<usize> = (0..nv).collect();
    fn find(uf: &mut [usize], mut x: usize) -> usize {
        while uf[x] != x {
            uf[x] = uf[uf[x]];
            x = uf[x];
        }
        x
    }
    let mut on_border = vec![false; nv];
    for &(a, b) in &border {
        let (x, y) = (li(a), li(b));
        on_border[x] = true;
        on_border[y] = true;
        let (rx, ry) = (find(&mut uf, x), find(&mut uf, y));
        if rx != ry {
            uf[rx.max(ry)] = rx.min(ry);
        }
    }
    let mut loop_of = vec![usize::MAX; nv];
    let mut roots: Vec<usize> = Vec::new();
    for i in 0..nv {
        if on_border[i] {
            let r = find(&mut uf, i);
            let id = match roots.iter().position(|&x| x == r) {
                Some(p) => p,
                None => {
                    roots.push(r);
                    roots.len() - 1
                }
            };
            loop_of[i] = id;
        }
    }
    let n_loops = roots.len();
    let n_e = inner.len() + border.len();
    let chi = nv as i64 - n_e as i64 + faces.len() as i64;
    // genus 0 with b loops: chi = 2 - b
    if chi != 2 - n_loops as i64 {
        return None;
    }
    // adjacency over interior edges
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nv];
    for &(a, b, l) in &inner {
        let (x, y) = (li(a), li(b));
        adj[x].push((y, l));
        adj[y].push((x, l));
    }
    let mut connected = vec![false; n_loops];
    connected[0] = true;
    let mut in_tree = vec![false; nv];
    for i in 0..nv {
        if loop_of[i] == 0 {
            in_tree[i] = true;
        }
    }
    let mut cuts: Vec<(u32, u32)> = Vec::new();
    for _ in 1..n_loops {
        crate::progress::checkpoint();
        let mut d = vec![f64::INFINITY; nv];
        let mut par = vec![usize::MAX; nv];
        let mut h = std::collections::BinaryHeap::new();
        for i in 0..nv {
            if in_tree[i] {
                d[i] = 0.0;
                h.push((std::cmp::Reverse(0u64), std::cmp::Reverse(i)));
            }
        }
        let mut hit = None;
        while let Some((std::cmp::Reverse(dk), std::cmp::Reverse(x))) = h.pop() {
            let dx = f64::from_bits(dk);
            if dx > d[x] {
                continue;
            }
            if loop_of[x] != usize::MAX && !connected[loop_of[x]] {
                hit = Some(x);
                break;
            }
            for &(y, l) in &adj[x] {
                let nd = dx + l;
                if nd < d[y] {
                    d[y] = nd;
                    par[y] = x;
                    h.push((std::cmp::Reverse(nd.to_bits()), std::cmp::Reverse(y)));
                }
            }
        }
        let x = hit?;
        let lp = loop_of[x];
        connected[lp] = true;
        for i in 0..nv {
            if loop_of[i] == lp {
                in_tree[i] = true;
            }
        }
        let mut cur = x;
        while par[cur] != usize::MAX {
            let p = par[cur];
            let (a, b) = (verts[cur], verts[p]);
            cuts.push((a.min(b), a.max(b)));
            in_tree[cur] = true;
            cur = p;
        }
    }
    cuts.sort_unstable();
    cuts.dedup();
    Some(cuts)
}

/// One attempt: the solved chart, whether it was exact, its class and cut count; None = not unrollable within bounds.
fn try_unroll(t: &Topo, faces: &[u32], p: &UvParams, inset: &mut [bool]) -> Option<(Solved, bool, usize)> {
    let disk = faces.len() == 1 || charts::is_disk(t, faces, inset);
    let cuts = if disk {
        Vec::new()
    } else {
        for &f in faces {
            inset[f as usize] = true;
        }
        let c = cut_graph(t, faces, inset);
        for &f in faces {
            inset[f as usize] = false;
        }
        c?
    };
    let cm: ChartMesh = param::chart_with_seams(t, faces, &cuts);
    if !param::local_disk(&cm) {
        return None;
    }
    let (mut uv, err) = param::unroll(&cm)?;
    param::normalize_area(&cm, &mut uv);
    let lim = p.max_stretch_linf;
    let within = |s: (f64, f64)| s.0 <= p.max_stretch && (lim == 0.0 || s.1 <= lim);
    let ok_start = valid(&cm, &uv);
    let s0 = param::stretch(&cm, &uv);
    let exact = err <= 1e-6 && ok_start && within(s0);
    let (uv, st) = if exact {
        (uv, s0)
    } else if ok_start && p.arap_iters > 0 {
        let mut r = param::arap(&cm, &uv, p.arap_iters);
        param::normalize_area(&cm, &mut r);
        let sr = param::stretch(&cm, &r);
        if valid(&cm, &r) && within(sr) {
            (r, sr)
        } else if within(s0) {
            (uv, s0)
        } else {
            return None;
        }
    } else {
        return None;
    };
    let fill = super::fill_of(&cm, &uv);
    let n_cuts = cuts.len();
    Some((Solved { cm, uv, l2: st.0, linf: st.1, method: 3, fill, frozen: true, axis: false }, exact, n_cuts))
}

/// Builds the developable charts on the faces still `free`; their faces are taken (`free` false). Deterministic.
#[allow(clippy::type_complexity)]
pub(super) fn dev_charts(t: &Topo, p: &UvParams, free: &mut [bool], rep: &mut DevReport) -> Vec<Solved> {
    let dp = &p.dev;
    let nf = t.n_faces();
    let nv = t.pos.len();
    let elig: Vec<bool> = (0..nf).map(|f| free[f] && t.area[f] > 0.0).collect();
    let cos_feat = dp.feature_deg.to_radians().cos();
    // regions: flood fill across non-feature edges
    let mut region = vec![u32::MAX; nf];
    let mut regions: Vec<Vec<u32>> = Vec::new();
    for s in 0..nf {
        if !elig[s] || region[s] != u32::MAX {
            continue;
        }
        let id = regions.len() as u32;
        let mut r = vec![s as u32];
        region[s] = id;
        let mut k = 0;
        while k < r.len() {
            let f = r[k] as usize;
            k += 1;
            for &g in &t.adj[f] {
                if g == NONE || !elig[g as usize] || region[g as usize] != u32::MAX {
                    continue;
                }
                if dot(t.normal[f], t.normal[g as usize]) < cos_feat {
                    continue;
                }
                region[g as usize] = id;
                r.push(g);
            }
        }
        r.sort_unstable();
        regions.push(r);
    }
    // Gaussian curvature inside each region: a vertex interior to the region (no region-border edge) whose angle
    // defect exceeds `defect_deg` takes its faces out; the rest splits into connected parts. Vertices on feature
    // edges (a cube corner, a cylinder rim) are region borders and do not count.
    let lim = dp.defect_deg.to_radians();
    let mut ang = vec![0.0f64; nv];
    let mut on_border = vec![false; nv];
    let mut drop = vec![false; nf];
    let mut local = vec![NONE; nf];
    let mut split_regions: Vec<Vec<u32>> = Vec::new();
    let mut dropped_faces = 0usize;
    for r in regions {
        crate::progress::checkpoint();
        let id = region[r[0] as usize];
        for &f in &r {
            let tv = t.vid[f as usize];
            let pts = tv.map(|v| t.pos[v as usize]);
            for k in 0..3 {
                ang[tv[k] as usize] += corner_angle(pts[k], pts[(k + 1) % 3], pts[(k + 2) % 3]);
                let g = t.adj[f as usize][k];
                if g == NONE || region[g as usize] != id {
                    on_border[tv[k] as usize] = true;
                    on_border[tv[(k + 1) % 3] as usize] = true;
                }
            }
        }
        let mut any = false;
        for &f in &r {
            if t.vid[f as usize].iter().any(|&v| !on_border[v as usize] && (std::f64::consts::TAU - ang[v as usize]).abs() > lim) {
                drop[f as usize] = true;
                any = true;
            }
        }
        for &f in &r {
            for v in t.vid[f as usize] {
                ang[v as usize] = 0.0;
                on_border[v as usize] = false;
            }
        }
        if !any {
            split_regions.push(r);
            continue;
        }
        let rest: Vec<u32> = r.iter().copied().filter(|&f| !drop[f as usize]).collect();
        dropped_faces += r.len() - rest.len();
        if !rest.is_empty() {
            split_regions.extend(charts::components(t, &rest, &mut local));
        }
    }
    rep.curved_faces += dropped_faces;
    let mut regions = split_regions;
    regions.retain(|r| r.len() >= dp.min_faces.max(1));
    // each region: unroll; on failure split in two and retry (depth 2), then give back
    let n_reg = regions.len();
    let done = std::sync::atomic::AtomicUsize::new(0);
    let results: Vec<(Vec<(Solved, bool, usize, u8)>, usize)> = regions
        .par_iter()
        .map_init(
            || (vec![false; nf], vec![NONE; nf]),
            |(inset, local), r| {
            crate::progress::checkpoint();
            let mut out = Vec::new();
            let mut fallback = 0usize;
            let mut stack: Vec<(Vec<u32>, u8)> = vec![(r.clone(), 0)];
            for _ in 0..64 {
                let Some((fs, depth)) = stack.pop() else { break };
                if fs.len() < dp.min_faces.max(1) {
                    fallback += 1;
                    continue;
                }
                match try_unroll(t, &fs, p, inset) {
                    Some((s, exact, cuts)) => {
                        let class = classify(t, &fs, dp.fit_deg);
                        out.push((s, exact, cuts, class));
                    }
                    None if depth < 2 && fs.len() >= 4 => {
                        let (mut a, mut b) = charts::split2(t, &fs, local);
                        a.sort_unstable();
                        b.sort_unstable();
                        stack.push((b, depth + 1));
                        stack.push((a, depth + 1));
                    }
                    None => fallback += 1,
                }
            }
            fallback += stack.len();
            crate::progress::tick(done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1, n_reg);
            (out, fallback)
        },
        )
        .collect();
    let mut sol = Vec::new();
    for (out, fb) in results {
        rep.fallback_regions += fb;
        for (s, exact, cuts, class) in out {
            rep.charts += 1;
            rep.faces += s.cm.faces.len();
            rep.exact += exact as usize;
            rep.cut_edges += cuts;
            match class {
                0 => rep.planes += 1,
                1 => rep.cylinders += 1,
                2 => rep.cones += 1,
                _ => rep.other += 1,
            }
            for &f in &s.cm.faces {
                free[f as usize] = false;
            }
            sol.push(s);
        }
    }
    sol
}

