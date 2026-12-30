//! Stage 1: chart segmentation by region growing (the cost terms of xatlas' clustered charts, MIT: normal
//! deviation + normal seams + roundness + border straightness, after Lévy, Petitjean, Ray, Maillot 2002 "Least
//! squares conformal maps" section 4 and Sander et al. 2002 "Signal-specialized parametrization"), with
//! farthest-point seeds (the next seed is the free face farthest, along the face graph, from every chart so far).
//! Re-written from the published description and xatlas' cost formulas, not line-ported.
//!
//! Charts are edge-connected by construction; [`make_disks`] splits every chart that is not a topological disk
//! (closed charts, handles, several borders, pinched vertices) in two by a two-seed graph Voronoi split, until
//! every part is a disk (a single triangle always is).

use super::topo::{Topo, NONE};
use crate::math::{dist, dot, norm, scale, V3};
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

/// Segmentation parameters (xatlas `ChartOptions` names where one exists).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SegParams {
    /// stop growing a chart when the cheapest candidate costs this much (xatlas `maxCost`)
    pub max_cost: f64,
    /// weight of `1 - dot(face normal, chart normal)` (xatlas `normalDeviationWeight`)
    pub normal_deviation_weight: f64,
    /// weight of the roundness change (xatlas `roundnessWeight`)
    pub roundness_weight: f64,
    /// weight of the border straightness reward (xatlas `straightnessWeight`)
    pub straightness_weight: f64,
    /// weight of crossing a sharp edge (xatlas `normalSeamWeight`; sharp = dihedral above `seam_deg`)
    pub normal_seam_weight: f64,
    /// dihedral angle (degrees) above which an edge counts as a normal seam
    pub seam_deg: f64,
    /// hard cap: a face whose normal deviates more than this from the chart normal is never added (degrees)
    pub max_normal_deg: f64,
    /// hard cap on a chart's area as a share of the mesh area (0 = off; xatlas `maxChartArea`)
    pub max_chart_area: f64,
}

impl Default for SegParams {
    fn default() -> Self {
        SegParams {
            max_cost: 2.0,
            normal_deviation_weight: 2.0,
            roundness_weight: 0.01,
            straightness_weight: 6.0,
            normal_seam_weight: 4.0,
            seam_deg: 40.0,
            max_normal_deg: 75.0,
            max_chart_area: 0.0,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
struct Key(f64);
impl Eq for Key {}
impl PartialOrd for Key {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Key {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.total_cmp(&o.0)
    }
}

fn unit(v: V3) -> V3 {
    let l = norm(v);
    if l > 0.0 && l.is_finite() {
        scale(v, 1.0 / l)
    } else {
        [0.0; 3]
    }
}

struct Grow {
    n_sum: V3,
    area: f64,
    border: f64,
}

/// Cost of adding face `f` to chart `c` (xatlas `computeCost`), or None when a hard cap refuses it.
#[allow(clippy::too_many_arguments)]
fn cost(t: &Topo, p: &SegParams, chart_of: &[u32], c: u32, g: &Grow, f: usize, cos_max: f64, cos_seam: f64, area_cap: f64) -> Option<f64> {
    let nc = unit(g.n_sum);
    let nf = t.normal[f];
    let degenerate = t.area[f] <= 0.0 || norm(nf) == 0.0;
    let d = if degenerate { 1.0 } else { dot(nf, nc) };
    if !degenerate && d < cos_max {
        return None;
    }
    let new_area = g.area + t.area[f];
    if area_cap > 0.0 && new_area > area_cap {
        return None;
    }
    let (mut l_in, mut l_out, mut seam, mut seam_len) = (0.0, 0.0, 0.0, 0.0);
    for k in 0..3 {
        let l = t.elen[f][k];
        let nb = t.adj[f][k];
        if nb != NONE && chart_of[nb as usize] == c {
            l_in += l;
            seam_len += l;
            let dn = dot(nf, t.normal[nb as usize]);
            if !degenerate && norm(t.normal[nb as usize]) > 0.0 && dn < cos_seam {
                seam += l * (1.0 - dn.clamp(-1.0, 1.0)).min(1.0);
            }
        } else {
            l_out += l;
        }
    }
    let new_border = g.border + l_out - l_in;
    let nd = (1.0 - d).clamp(0.0, 1.0);
    let round = if g.border > 0.0 && g.area > 0.0 && new_border > 0.0 && new_area > 0.0 {
        1.0 - (g.border * g.border / g.area) / (new_border * new_border / new_area)
    } else {
        0.0
    };
    let straight = if l_in + l_out > 0.0 { ((l_out - l_in) / (l_out + l_in)).min(0.0) } else { 0.0 };
    let seam_m = if seam_len > 0.0 { seam / seam_len } else { 0.0 };
    Some(p.normal_deviation_weight * nd + p.normal_seam_weight * seam_m + p.roundness_weight * round + p.straightness_weight * straight)
}

/// Region growing with farthest-point seeds. Returns charts as face lists (sorted ascending), in creation order.
pub(crate) fn segment(t: &Topo, p: &SegParams) -> Vec<Vec<u32>> {
    let nf = t.n_faces();
    let mut chart_of = vec![NONE; nf];
    let mut charts: Vec<Vec<u32>> = Vec::new();
    let cos_max = p.max_normal_deg.clamp(0.0, 180.0).to_radians().cos();
    let cos_seam = p.seam_deg.clamp(0.0, 180.0).to_radians().cos();
    let total_area: f64 = t.area.iter().sum();
    let area_cap = if p.max_chart_area > 0.0 { p.max_chart_area * total_area } else { 0.0 };
    // farthest-point seeds: graph distance (centroid steps) to the nearest assigned face
    let mut gdist = vec![f64::INFINITY; nf];
    // seed heap: (distance, area, lower index first)
    let mut seeds: BinaryHeap<(Key, Key, Reverse<u32>)> = (0..nf).map(|f| (Key(f64::INFINITY), Key(t.area[f]), Reverse(f as u32))).collect();
    loop {
        crate::progress::checkpoint();
        let mut seed = None;
        while let Some((Key(d), _, Reverse(f))) = seeds.pop() {
            if chart_of[f as usize] == NONE && d == gdist[f as usize] {
                seed = Some(f as usize);
                break;
            }
        }
        let Some(seed) = seed else { break };
        let c = charts.len() as u32;
        let mut faces = Vec::new();
        let mut g = Grow { n_sum: [0.0; 3], area: 0.0, border: 0.0 };
        let mut heap: BinaryHeap<(Reverse<Key>, Reverse<u32>)> = BinaryHeap::new();
        let add = |f: usize, g: &mut Grow, chart_of: &mut Vec<u32>, faces: &mut Vec<u32>| {
            let (mut l_in, mut l_out) = (0.0, 0.0);
            for k in 0..3 {
                let nb = t.adj[f][k];
                if nb != NONE && chart_of[nb as usize] == c {
                    l_in += t.elen[f][k];
                } else {
                    l_out += t.elen[f][k];
                }
            }
            chart_of[f] = c;
            faces.push(f as u32);
            g.n_sum = [
                g.n_sum[0] + t.normal[f][0] * t.area[f],
                g.n_sum[1] + t.normal[f][1] * t.area[f],
                g.n_sum[2] + t.normal[f][2] * t.area[f],
            ];
            g.area += t.area[f];
            g.border += l_out - l_in;
        };
        add(seed, &mut g, &mut chart_of, &mut faces);
        if norm(g.n_sum) == 0.0 {
            g.n_sum = t.normal[seed];
        }
        let push_nbrs = |f: usize, g: &Grow, chart_of: &Vec<u32>, heap: &mut BinaryHeap<(Reverse<Key>, Reverse<u32>)>| {
            for &nb in &t.adj[f] {
                if nb != NONE && chart_of[nb as usize] == NONE {
                    if let Some(cst) = cost(t, p, chart_of, c, g, nb as usize, cos_max, cos_seam, area_cap) {
                        heap.push((Reverse(Key(cst)), Reverse(nb)));
                    }
                }
            }
        };
        push_nbrs(seed, &g, &chart_of, &mut heap);
        while let Some((Reverse(Key(old)), Reverse(f))) = heap.pop() {
            let f = f as usize;
            if chart_of[f] != NONE {
                continue;
            }
            let Some(now) = cost(t, p, &chart_of, c, &g, f, cos_max, cos_seam, area_cap) else { continue };
            if (now - old).abs() > 1e-12 * (1.0 + old.abs()) {
                heap.push((Reverse(Key(now)), Reverse(f as u32)));
                continue;
            }
            if now >= p.max_cost {
                break;
            }
            add(f, &mut g, &mut chart_of, &mut faces);
            push_nbrs(f, &g, &chart_of, &mut heap);
        }
        // distances from this chart (multi-source Dijkstra; distances only decrease)
        let mut dq: BinaryHeap<(Reverse<Key>, u32)> = BinaryHeap::new();
        for &f in &faces {
            gdist[f as usize] = 0.0;
            dq.push((Reverse(Key(0.0)), f));
        }
        while let Some((Reverse(Key(d)), f)) = dq.pop() {
            if d > gdist[f as usize] {
                continue;
            }
            for &nb in &t.adj[f as usize] {
                if nb == NONE {
                    continue;
                }
                let nd = d + dist(t.centroid[f as usize], t.centroid[nb as usize]);
                if nd < gdist[nb as usize] {
                    gdist[nb as usize] = nd;
                    dq.push((Reverse(Key(nd)), nb));
                    if chart_of[nb as usize] == NONE {
                        seeds.push((Key(nd), Key(t.area[nb as usize]), Reverse(nb)));
                    }
                }
            }
        }
        faces.sort_unstable();
        charts.push(faces);
    }
    charts
}

/// True when the faces (edge-connected) form a topological disk: Euler characteristic 1 and every vertex's faces
/// form one fan.
pub(crate) fn is_disk(t: &Topo, faces: &[u32], inset: &mut [bool]) -> bool {
    for &f in faces {
        inset[f as usize] = true;
    }
    let mut verts: Vec<u32> = faces.iter().flat_map(|&f| t.vid[f as usize]).collect();
    verts.sort_unstable();
    // per vertex: incident chart faces (n) and incident interior chart edges (e)
    let mut inner_edges = 0usize;
    let mut ve: Vec<(u32, i32)> = Vec::with_capacity(faces.len() * 6);
    for &f in faces {
        let tv = t.vid[f as usize];
        for k in 0..3 {
            ve.push((tv[k], 1));
            let nb = t.adj[f as usize][k];
            if nb != NONE && inset[nb as usize] && nb > f {
                inner_edges += 1;
                ve.push((tv[k], -1));
                ve.push((tv[(k + 1) % 3], -1));
            }
        }
    }
    for &f in faces {
        inset[f as usize] = false;
    }
    verts.dedup();
    let nfc = faces.len();
    let border_edges = 3 * nfc - 2 * inner_edges;
    if border_edges < 3 {
        return false;
    }
    let e = inner_edges + border_edges;
    let chi = verts.len() as i64 - e as i64 + nfc as i64;
    if chi != 1 {
        return false;
    }
    ve.sort_unstable();
    let mut i = 0;
    while i < ve.len() {
        let v = ve[i].0;
        let mut s = 0i32;
        while i < ve.len() && ve[i].0 == v {
            s += ve[i].1;
            i += 1;
        }
        // fans = faces - inner edges for open fans; a closed fan (interior vertex) gives 0
        if s > 1 {
            return false;
        }
    }
    true
}

/// Splits an edge-connected face set in two by a graph Voronoi split from two far-apart faces (double sweep).
/// Both parts are edge-connected (each face's shortest-path parent carries its label). Needs >= 2 faces.
pub(crate) fn split2(t: &Topo, faces: &[u32], local: &mut [u32]) -> (Vec<u32>, Vec<u32>) {
    for (i, &f) in faces.iter().enumerate() {
        local[f as usize] = i as u32;
    }
    let n = faces.len();
    let sweep = |srcs: &[usize], label: &mut Vec<u8>, d: &mut Vec<f64>| {
        d.iter_mut().for_each(|x| *x = f64::INFINITY);
        label.iter_mut().for_each(|x| *x = u8::MAX);
        let mut q: BinaryHeap<(Reverse<Key>, Reverse<u32>, u8)> = BinaryHeap::new();
        for (li, &s) in srcs.iter().enumerate() {
            d[s] = 0.0;
            label[s] = li as u8;
            q.push((Reverse(Key(0.0)), Reverse(s as u32), li as u8));
        }
        while let Some((Reverse(Key(dd)), Reverse(i), lab)) = q.pop() {
            let i = i as usize;
            if dd > d[i] || label[i] != lab {
                continue;
            }
            let f = faces[i] as usize;
            for &nb in &t.adj[f] {
                if nb == NONE || local[nb as usize] == NONE {
                    continue;
                }
                let j = local[nb as usize] as usize;
                let nd = dd + dist(t.centroid[f], t.centroid[nb as usize]);
                if nd < d[j] || (nd == d[j] && lab < label[j]) {
                    d[j] = nd;
                    label[j] = lab;
                    q.push((Reverse(Key(nd)), Reverse(j as u32), lab));
                }
            }
        }
    };
    let mut d = vec![0.0; n];
    let mut label = vec![0u8; n];
    let far = |d: &Vec<f64>| -> usize {
        let mut best = 0;
        for i in 0..d.len() {
            if d[i].is_finite() && d[i] > d[best] {
                best = i;
            }
        }
        best
    };
    sweep(&[0], &mut label, &mut d);
    let a = far(&d);
    sweep(&[a], &mut label, &mut d);
    let mut b = far(&d);
    if b == a {
        b = if a == 0 { 1 } else { 0 };
    }
    sweep(&[a, b], &mut label, &mut d);
    let (mut p0, mut p1) = (Vec::new(), Vec::new());
    for i in 0..n {
        // unreachable faces (should not happen: charts are connected) go with part 0
        if label[i] == 1 {
            p1.push(faces[i]);
        } else {
            p0.push(faces[i]);
        }
    }
    for &f in faces {
        local[f as usize] = NONE;
    }
    if p1.is_empty() {
        // degenerate: move the last face over so both parts are non-empty (sizes still shrink)
        p1.push(p0.pop().expect("n >= 2"));
    }
    (p0, p1)
}

/// Edge-connected components of a face set (sorted face lists, ordered by smallest face).
pub(crate) fn components(t: &Topo, faces: &[u32], local: &mut [u32]) -> Vec<Vec<u32>> {
    for (i, &f) in faces.iter().enumerate() {
        local[f as usize] = i as u32;
    }
    let mut seen = vec![false; faces.len()];
    let mut out = Vec::new();
    for s in 0..faces.len() {
        if seen[s] {
            continue;
        }
        let mut comp = vec![faces[s]];
        seen[s] = true;
        let mut k = 0;
        while k < comp.len() {
            let f = comp[k] as usize;
            k += 1;
            for &nb in &t.adj[f] {
                if nb != NONE && local[nb as usize] != NONE && !seen[local[nb as usize] as usize] {
                    seen[local[nb as usize] as usize] = true;
                    comp.push(nb);
                }
            }
        }
        comp.sort_unstable();
        out.push(comp);
    }
    for &f in faces {
        local[f as usize] = NONE;
    }
    out
}

/// Splits every chart that is not a disk until all parts are disks (bounded: each split shrinks a part).
pub(crate) fn make_disks(t: &Topo, charts: Vec<Vec<u32>>) -> Vec<Vec<u32>> {
    let mut inset = vec![false; t.n_faces()];
    let mut local = vec![NONE; t.n_faces()];
    let mut out = Vec::with_capacity(charts.len());
    let mut stack: Vec<Vec<u32>> = charts.into_iter().rev().collect();
    while let Some(c) = stack.pop() {
        crate::progress::checkpoint();
        if c.len() <= 1 || is_disk(t, &c, &mut inset) {
            out.push(c);
            continue;
        }
        let (mut a, mut b) = split2(t, &c, &mut local);
        a.sort_unstable();
        b.sort_unstable();
        stack.push(b);
        stack.push(a);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::TriMesh;

    /// `2n x n` grid over u in [-1, 1], v in [0, 1]; the u > 0 half is folded up about the v axis by `deg`, so the two
    /// halves' normals differ by `deg`. Faces 0..n*n (u < 0 half first) are the flat half.
    fn folded(n: usize, deg: f64) -> TriMesh {
        let (c, s) = (deg.to_radians().cos(), deg.to_radians().sin());
        let mut pos = Vec::new();
        for j in 0..=n {
            for i in 0..=2 * n {
                let (u, v) = (-1.0 + i as f64 / n as f64, j as f64 / n as f64);
                pos.push(if u <= 0.0 { [u, v, 0.0] } else { [u * c, v, u * s] });
            }
        }
        let id = |i: usize, j: usize| (j * (2 * n + 1) + i) as u32;
        let mut tris = Vec::new();
        for half in [0..n, n..2 * n] {
            for j in 0..n {
                for i in half.clone() {
                    tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
                    tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
                }
            }
        }
        TriMesh::new(pos, tris)
    }

    // FYM-STR2 (AUD2c survivor U3, normal hard cap): with the soft normal terms off, a face whose normal deviates
    // more than `max_normal_deg` (75) from the chart normal is never added: a fold of 80 degrees stays two charts.
    #[test]
    fn str2_normal_cap_keeps_an_80_degree_fold_in_two_charts() {
        let m = folded(4, 80.0);
        let t = Topo::build(&m);
        let p = SegParams { normal_deviation_weight: 0.0, normal_seam_weight: 0.0, ..Default::default() };
        let charts = segment(&t, &p);
        assert_eq!(charts.len(), 2, "{charts:?}");
        let mut seen = [false; 64];
        for ch in &charts {
            assert_eq!(ch.len(), 32, "expected 32 faces per side: {ch:?}");
            let flat = ch.iter().filter(|&&f| (f as usize) < 32).count();
            assert!(flat == 0 || flat == ch.len(), "a chart mixes the two halves: {ch:?}");
            for &f in ch {
                let fi = f as usize;
                assert!(fi < 64 && !seen[fi], "duplicate or out-of-range face {fi}: {charts:?}");
                seen[fi] = true;
            }
        }
        assert!(seen.iter().all(|&x| x), "charts do not cover 0..64: {charts:?}");
    }

    // FYM-STR2 (AUD2c survivor U4, area hard cap): with `max_chart_area` 0.25 no chart is larger than a quarter of
    // the mesh area.
    #[test]
    fn str2_chart_area_cap_holds() {
        let m = folded(4, 0.0);
        let t = Topo::build(&m);
        let total: f64 = t.area.iter().sum();
        let charts = segment(&t, &SegParams { max_chart_area: 0.25, ..Default::default() });
        assert!(charts.len() >= 4, "area cap 0.25 needs >= 4 charts, got {}", charts.len());
        let mut seen = vec![false; m.n_faces()];
        for ch in &charts {
            assert!(!ch.is_empty(), "empty chart returned: {charts:?}");
            for &f in ch {
                let fi = f as usize;
                assert!(fi < m.n_faces() && !seen[fi], "duplicate or out-of-range face {fi}: {charts:?}");
                seen[fi] = true;
            }
            let a: f64 = ch.iter().map(|&f| t.area[f as usize]).sum();
            assert!(a <= 0.25 * total * (1.0 + 1e-9), "chart area {a} > 0.25 x {total}: {} charts", charts.len());
        }
        assert!(seen.iter().all(|&x| x), "charts do not partition all {} faces", m.n_faces());
    }
}
