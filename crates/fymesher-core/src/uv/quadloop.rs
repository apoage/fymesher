//! FYM-UV4 item 2: charts that follow the edge loops of a quad (or quad-dominant) input (opt-in, `quad.on` /
//! `fymesher uv --quad-loops`).
//!
//! Sources (published methods; nothing invented):
//! - Quads are recovered from the triangles: two triangles sharing an edge become one quad when the edge is the longest
//!   edge of both, their four corners are all within `pair_deg` of 90 degrees and their normals within `pair_deg`
//!   (greedy best-first pairing, the classical
//!   triangle-to-quad conversion, e.g. Blender's "Tris to Quads" join by angle limits). A fan-triangulated quad OBJ
//!   (what the loaders make of `fymesher quad` output) pairs back to its quads.
//! - Patch layout: the motorcycle graph of the quad mesh (Eppstein, Goodrich, Kim, Tamstorf 2008 "Motorcycle graphs:
//!   canonical quad mesh partitioning"): from every extraordinary vertex (interior valence != 4, border vertex with
//!   more than 2 quads) a trail runs straight along the edge loops (at a regular vertex: the opposite edge), one edge
//!   per step for all trails at once, and stops on reaching a vertex another trail (or itself) has reached, the border,
//!   or another extraordinary vertex; when two trails reach a vertex in the same step the lower id continues. The
//!   trails and the border cut the quads into rectangular grid patches; a patch that still wraps around (a tube with
//!   no extraordinary vertex) gets an extra straight trail (bounded).
//! - Rectification of grid charts: integer grid coordinates per patch by breadth-first propagation across quad sides;
//!   column widths / row heights = mean 3D length of that column's / row's edges, so every edge loop is an axis-aligned
//!   straight line in UV and the texel density follows the 3D edge lengths (uniform over the atlas, like every chart).
//!   A patch whose worst triangle stretch exceeds `max_linf` (or whose L2 exceeds the global bound) is cut in two along
//!   its middle loop (still grids), recursively; a single quad that still fails goes back to the default pipeline.
//!   Neighbouring patches whose union is still one embedded grid within the bounds (a full rectangle with `rect_only`)
//!   are merged (patch merging of
//!   the motorcycle-graph layout; Bommes et al. 2011 "Global structure optimization of quadrilateral meshes" merge
//!   T-mesh patches the same way).

use super::param::{self, ChartMesh, P2};
use super::topo::{Topo, NONE};
use super::{valid, Solved, UvParams};
use crate::math::{dist, dot, sub};
use std::collections::HashMap;

/// Quad-loop chart parameters (FYM-UV4).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct QuadParams {
    /// build grid charts along the edge loops first (needs a quad or quad-dominant input)
    pub on: bool,
    /// triangle pairing tolerance (degrees): corner angles off 90 and normal deviation
    pub pair_deg: f64,
    /// at least this share of the faces must pair into quads, else the input is not treated as quads
    pub min_share: f64,
    /// worst triangle stretch (Sander Linf) a grid chart may have; above it the patch is cut along its middle loop
    pub max_linf: f64,
    /// merge neighbouring patches whose union is still a rectangle grid within the bounds
    pub merge: bool,
    /// merges must give a full rectangle (false: any union that is still one embedded grid, e.g. an L shape; its loops
    /// stay straight and axis-aligned)
    pub rect_only: bool,
    /// tolerance (degrees) for two consecutive triangles that split one quad, (a, b, c) then (a, c, d) or (c, d, a)
    /// (how OBJ / glTF loaders and exporters triangulate a quad); such pairs are taken first, without the longest-edge
    /// test
    pub consecutive_deg: f64,
}

impl Default for QuadParams {
    fn default() -> Self {
        QuadParams { on: false, pair_deg: 25.0, min_share: 0.5, max_linf: 1.25, merge: true, rect_only: false, consecutive_deg: 45.0 }
    }
}

impl QuadParams {
    pub(crate) fn validate(&self) -> Result<(), String> {
        if !(self.pair_deg.is_finite() && (0.0..=90.0).contains(&self.pair_deg)) {
            return Err(format!("quad.pair_deg {} outside 0..=90", self.pair_deg));
        }
        if !(self.min_share.is_finite() && (0.0..=1.0).contains(&self.min_share)) {
            return Err(format!("quad.min_share {} outside 0..=1", self.min_share));
        }
        if !(self.consecutive_deg.is_finite() && (0.0..=90.0).contains(&self.consecutive_deg)) {
            return Err(format!("quad.consecutive_deg {} outside 0..=90", self.consecutive_deg));
        }
        if !(self.max_linf.is_finite() && self.max_linf >= 1.0) {
            return Err(format!("quad.max_linf {} must be finite and >= 1", self.max_linf));
        }
        Ok(())
    }
}

/// Counts for the report.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct QuadReport {
    /// quads recovered from triangle pairs
    pub quads: usize,
    /// share of the faces in quads
    pub quad_share: f64,
    pub extraordinary: usize,
    pub trails: usize,
    /// motorcycle-graph patches (before splits and merges)
    pub patches: usize,
    pub splits: usize,
    pub merges: usize,
    /// grid charts in the output and their faces
    pub charts: usize,
    pub faces: usize,
    /// faces given back to the default pipeline (unpaired triangles, failed single quads)
    pub fallback_faces: usize,
}

fn angle(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let (u, v) = (sub(a, b), sub(c, b));
    let (lu, lv) = (dot(u, u).sqrt(), dot(v, v).sqrt());
    if !(lu > 0.0 && lv > 0.0) {
        return 0.0;
    }
    (dot(u, v) / (lu * lv)).clamp(-1.0, 1.0).acos()
}

struct Quads {
    /// welded vertex ids, counter-clockwise
    v: Vec<[u32; 4]>,
    /// the two triangles
    f: Vec<[u32; 2]>,
    /// neighbour quad across side s (v[s] -> v[s+1]) or NONE
    adj: Vec<[u32; 4]>,
}

fn pair(t: &Topo, p: &QuadParams) -> Quads {
    let nf = t.n_faces();
    let lim = p.pair_deg.to_radians();
    let lim_c = p.consecutive_deg.to_radians();
    let mut cand: Vec<(bool, f64, u32, u32, u8)> = Vec::new();
    for f in 0..nf {
        for k in 0..3 {
            let g = t.adj[f][k];
            if g == NONE || (g as usize) < f {
                continue;
            }
            let tf = t.vid[f];
            let (v0, v1, v2) = (tf[k], tf[(k + 1) % 3], tf[(k + 2) % 3]);
            let Some(w) = t.vid[g as usize].iter().copied().find(|&x| x != v0 && x != v1) else { continue };
            // a loader's split of one quad: f = (a, b, c), then g = (a, c, d) (fan) or g = (c, d, a) (trimesh), joined
            // along (c, a)
            let tg = t.vid[g as usize];
            let consecutive = g as usize == f + 1
                && k == 2
                && ((tg[0] == tf[0] && tg[1] == tf[2]) || (tg[0] == tf[2] && tg[2] == tf[0]));
            let l = if consecutive { lim_c } else { lim };
            if w == v2 || dot(t.normal[f], t.normal[g as usize]) < l.cos() {
                continue;
            }
            // the shared edge is the diagonal: the longest edge of both triangles (not asked of consecutive pairs)
            let (lf, lg) = (t.elen[f], t.elen[g as usize]);
            let diag = lf[k];
            if !consecutive && (lf.iter().any(|&l| l > diag) || lg.iter().any(|&l| l > diag * (1.0 + 1e-9))) {
                continue;
            }
            let q = [v1, v2, v0, w].map(|v| t.pos[v as usize]);
            let mut worst = 0.0f64;
            for i in 0..4 {
                worst = worst.max((angle(q[(i + 3) % 4], q[i], q[(i + 1) % 4]) - std::f64::consts::FRAC_PI_2).abs());
            }
            if worst <= l {
                cand.push((!consecutive, worst, f as u32, g, k as u8));
            }
        }
    }
    cand.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then((a.2, a.3).cmp(&(b.2, b.3))));
    let mut used = vec![false; nf];
    let mut v = Vec::new();
    let mut fs = Vec::new();
    for (_, _, f, g, k) in cand {
        if used[f as usize] || used[g as usize] {
            continue;
        }
        used[f as usize] = true;
        used[g as usize] = true;
        let tf = t.vid[f as usize];
        let k = k as usize;
        let (v0, v1, v2) = (tf[k], tf[(k + 1) % 3], tf[(k + 2) % 3]);
        let w = t.vid[g as usize].iter().copied().find(|&x| x != v0 && x != v1).expect("checked");
        v.push([v1, v2, v0, w]);
        fs.push([f, g]);
    }
    // quad of a face, then quad adjacency through the triangles' adjacency
    let mut qof = vec![NONE; nf];
    for (q, ff) in fs.iter().enumerate() {
        qof[ff[0] as usize] = q as u32;
        qof[ff[1] as usize] = q as u32;
    }
    let mut adj = vec![[NONE; 4]; v.len()];
    for q in 0..v.len() {
        for s in 0..4 {
            let (a, b) = (v[q][s], v[q][(s + 1) % 4]);
            'tri: for &f in &fs[q] {
                let tv = t.vid[f as usize];
                for k in 0..3 {
                    if tv[k] == a && tv[(k + 1) % 3] == b {
                        let h = t.adj[f as usize][k];
                        if h != NONE && qof[h as usize] != NONE && qof[h as usize] != q as u32 {
                            adj[q][s] = qof[h as usize];
                        }
                        break 'tri;
                    }
                }
            }
        }
    }
    Quads { v, f: fs, adj }
}

/// Per vertex: incident quads (CSR) and whether it is on the quad mesh's border.
struct VertQuads {
    start: Vec<usize>,
    list: Vec<u32>,
    border: Vec<bool>,
}

fn vert_quads(nv: usize, qs: &Quads) -> VertQuads {
    let mut cnt = vec![0usize; nv + 1];
    for q in &qs.v {
        for &x in q {
            cnt[x as usize + 1] += 1;
        }
    }
    for i in 0..nv {
        cnt[i + 1] += cnt[i];
    }
    let mut fill = cnt.clone();
    let mut list = vec![0u32; cnt[nv]];
    let mut border = vec![false; nv];
    for (qi, q) in qs.v.iter().enumerate() {
        for (s, &x) in q.iter().enumerate() {
            list[fill[x as usize]] = qi as u32;
            fill[x as usize] += 1;
            if qs.adj[qi][s] == NONE {
                border[x as usize] = true;
                border[q[(s + 1) % 4] as usize] = true;
            }
        }
    }
    VertQuads { start: cnt, list, border }
}

impl VertQuads {
    fn of(&self, v: u32) -> &[u32] {
        &self.list[self.start[v as usize]..self.start[v as usize + 1]]
    }
}

/// Undirected edge key.
fn ek(a: u32, b: u32) -> (u32, u32) {
    (a.min(b), a.max(b))
}

/// Neighbours of `v` along quad sides (sorted, unique).
fn nbrs(qs: &Quads, vq: &VertQuads, v: u32) -> Vec<u32> {
    let mut n = Vec::with_capacity(8);
    for &q in vq.of(v) {
        let qv = qs.v[q as usize];
        let i = qv.iter().position(|&x| x == v).expect("incident");
        n.push(qv[(i + 1) % 4]);
        n.push(qv[(i + 3) % 4]);
    }
    n.sort_unstable();
    n.dedup();
    n
}

fn regular_interior(qs: &Quads, vq: &VertQuads, v: u32) -> bool {
    !vq.border[v as usize] && vq.of(v).len() == 4 && nbrs(qs, vq, v).len() == 4
}

/// The edge opposite (u, v) at a regular interior vertex v.
fn straight(qs: &Quads, vq: &VertQuads, u: u32, v: u32) -> Option<u32> {
    let n = nbrs(qs, vq, v);
    let mut side: Vec<u32> = Vec::new();
    for &q in vq.of(v) {
        let qv = qs.v[q as usize];
        let i = qv.iter().position(|&x| x == v).expect("incident");
        let (a, b) = (qv[(i + 1) % 4], qv[(i + 3) % 4]);
        if a == u {
            side.push(b);
        } else if b == u {
            side.push(a);
        }
    }
    let rest: Vec<u32> = n.into_iter().filter(|&x| x != u && !side.contains(&x)).collect();
    (rest.len() == 1).then(|| rest[0])
}

/// Patches: quads flood-filled across sides that are not cut. Returns patch id per quad and the patch list.
fn patches(qs: &Quads, cut: &std::collections::BTreeSet<(u32, u32)>, only: Option<&[bool]>) -> Vec<Vec<u32>> {
    let nq = qs.v.len();
    let mut pid = vec![NONE; nq];
    let mut out = Vec::new();
    for s in 0..nq {
        if pid[s] != NONE || only.is_some_and(|o| !o[s]) {
            continue;
        }
        let id = out.len() as u32;
        pid[s] = id;
        let mut l = vec![s as u32];
        let mut k = 0;
        while k < l.len() {
            let q = l[k] as usize;
            k += 1;
            for sd in 0..4 {
                let r = qs.adj[q][sd];
                if r == NONE || pid[r as usize] != NONE || only.is_some_and(|o| !o[r as usize]) {
                    continue;
                }
                if cut.contains(&ek(qs.v[q][sd], qs.v[q][(sd + 1) % 4])) {
                    continue;
                }
                pid[r as usize] = id;
                l.push(r);
            }
        }
        l.sort_unstable();
        out.push(l);
    }
    out
}

/// Integer grid coordinates of a patch (vertex -> (i, j)); None when the patch is not an embedded grid.
fn grid(qs: &Quads, patch: &[u32]) -> Option<HashMap<u32, (i64, i64)>> {
    let inp: std::collections::HashSet<u32> = patch.iter().copied().collect();
    let mut c: HashMap<u32, (i64, i64)> = HashMap::with_capacity(patch.len() * 2);
    let q0 = patch[0];
    let v0 = qs.v[q0 as usize];
    for (k, xy) in [(0, 0), (1, 0), (1, 1), (0, 1)].into_iter().enumerate() {
        c.insert(v0[k], xy);
    }
    let mut seen: std::collections::HashSet<u32> = std::collections::HashSet::from([q0]);
    let mut queue = std::collections::VecDeque::from([q0]);
    while let Some(q) = queue.pop_front() {
        let qv = qs.v[q as usize];
        let cc: Vec<(i64, i64)> = qv.iter().map(|x| c[x]).collect();
        // a unit square, counter-clockwise
        for s in 0..4 {
            let (a, b) = (cc[s], cc[(s + 1) % 4]);
            let d = (b.0 - a.0, b.1 - a.1);
            if d.0.abs() + d.1.abs() != 1 {
                return None;
            }
            let e = (cc[(s + 2) % 4].0 - b.0, cc[(s + 2) % 4].1 - b.1);
            // left turn
            if d.0 * e.1 - d.1 * e.0 != 1 {
                return None;
            }
        }
        for s in 0..4 {
            let r = qs.adj[q as usize][s];
            if r == NONE || !inp.contains(&r) || seen.contains(&r) {
                continue;
            }
            // patches are cut along their sides; a neighbour in the patch across a cut side does not exist
            let (a, b) = (qv[s], qv[(s + 1) % 4]);
            let rv = qs.v[r as usize];
            let j = (0..4).find(|&j| rv[j] == b && rv[(j + 1) % 4] == a)?;
            let (ca, cb) = (c[&a], c[&b]);
            let d = (cb.0 - ca.0, cb.1 - ca.1);
            let out = (d.1, -d.0);
            let want = [(rv[(j + 2) % 4], (ca.0 + out.0, ca.1 + out.1)), (rv[(j + 3) % 4], (cb.0 + out.0, cb.1 + out.1))];
            for (x, xy) in want {
                match c.get(&x) {
                    Some(&old) if old != xy => return None,
                    Some(_) => {}
                    None => {
                        c.insert(x, xy);
                    }
                }
            }
            seen.insert(r);
            queue.push_back(r);
        }
    }
    if seen.len() != patch.len() {
        return None;
    }
    // embedded: distinct vertices, distinct cells
    let mut xy: Vec<(i64, i64)> = c.values().copied().collect();
    xy.sort_unstable();
    if xy.windows(2).any(|w| w[0] == w[1]) {
        return None;
    }
    let mut cells: Vec<(i64, i64)> = patch
        .iter()
        .map(|&q| {
            let v = qs.v[q as usize];
            v.iter().map(|x| c[x]).min().expect("4")
        })
        .collect();
    cells.sort_unstable();
    if cells.windows(2).any(|w| w[0] == w[1]) {
        return None;
    }
    Some(c)
}

/// The rectified chart of a grid patch (None when its stretch is above the bounds).
fn rectify(t: &Topo, qs: &Quads, patch: &[u32], c: &HashMap<u32, (i64, i64)>, p: &UvParams) -> Option<Solved> {
    let (i0, i1) = c.values().fold((i64::MAX, i64::MIN), |m, x| (m.0.min(x.0), m.1.max(x.0)));
    let (j0, j1) = c.values().fold((i64::MAX, i64::MIN), |m, x| (m.0.min(x.1), m.1.max(x.1)));
    let (ni, nj) = ((i1 - i0) as usize, (j1 - j0) as usize);
    let (mut wsum, mut wn) = (vec![0.0; ni], vec![0usize; ni]);
    let (mut hsum, mut hn) = (vec![0.0; nj], vec![0usize; nj]);
    let mut edges: Vec<(u32, u32)> = Vec::new();
    for &q in patch {
        let v = qs.v[q as usize];
        for s in 0..4 {
            edges.push(ek(v[s], v[(s + 1) % 4]));
        }
    }
    edges.sort_unstable();
    edges.dedup();
    for (a, b) in edges {
        let (ca, cb) = (c[&a], c[&b]);
        let l = dist(t.pos[a as usize], t.pos[b as usize]);
        if ca.1 == cb.1 {
            let i = (ca.0.min(cb.0) - i0) as usize;
            wsum[i] += l;
            wn[i] += 1;
        } else {
            let j = (ca.1.min(cb.1) - j0) as usize;
            hsum[j] += l;
            hn[j] += 1;
        }
    }
    let mut u = vec![0.0; ni + 1];
    for i in 0..ni {
        u[i + 1] = u[i] + if wn[i] > 0 { wsum[i] / wn[i] as f64 } else { 0.0 };
    }
    let mut w = vec![0.0; nj + 1];
    for j in 0..nj {
        w[j + 1] = w[j] + if hn[j] > 0 { hsum[j] / hn[j] as f64 } else { 0.0 };
    }
    let mut faces: Vec<u32> = patch.iter().flat_map(|&q| qs.f[q as usize]).collect();
    faces.sort_unstable();
    let cm = ChartMesh::new(t, &faces);
    let uv: Vec<P2> = cm
        .verts
        .iter()
        .map(|v| {
            let (i, j) = c[v];
            [u[(i - i0) as usize], w[(j - j0) as usize]]
        })
        .collect();
    let (l2, linf) = param::stretch(&cm, &uv);
    let lim = p.quad.max_linf;
    if !(l2 <= p.max_stretch.max(lim)) || !(linf <= lim) || !valid(&cm, &uv) {
        return None;
    }
    let fill = super::fill_of(&cm, &uv);
    Some(Solved { cm, uv, l2, linf, method: 4, fill, frozen: true, axis: true })
}

/// Splits a grid patch in two along its middle loop (longer direction). None when it is a single quad.
fn halve(qs: &Quads, patch: &[u32], c: &HashMap<u32, (i64, i64)>) -> Option<(Vec<u32>, Vec<u32>)> {
    let cell = |q: u32| qs.v[q as usize].iter().map(|x| c[x]).min().expect("4");
    let (i0, i1) = patch.iter().map(|&q| cell(q).0).fold((i64::MAX, i64::MIN), |m, x| (m.0.min(x), m.1.max(x)));
    let (j0, j1) = patch.iter().map(|&q| cell(q).1).fold((i64::MAX, i64::MIN), |m, x| (m.0.min(x), m.1.max(x)));
    let (di, dj) = (i1 - i0 + 1, j1 - j0 + 1);
    if di <= 1 && dj <= 1 {
        return None;
    }
    let (a, b): (Vec<u32>, Vec<u32>) = if di >= dj {
        let m = i0 + di / 2;
        patch.iter().copied().partition(|&q| cell(q).0 < m)
    } else {
        let m = j0 + dj / 2;
        patch.iter().copied().partition(|&q| cell(q).1 < m)
    };
    (!a.is_empty() && !b.is_empty()).then_some((a, b))
}

/// Builds grid charts on a quad or quad-dominant input; their faces are taken (`free` false). Deterministic.
pub(super) fn quad_charts(t: &Topo, p: &UvParams, free: &mut [bool], rep: &mut QuadReport) -> Vec<Solved> {
    let qp = &p.quad;
    let nf = t.n_faces();
    let qs = pair(t, qp);
    rep.quads = qs.v.len();
    rep.quad_share = if nf > 0 { 2.0 * qs.v.len() as f64 / nf as f64 } else { 0.0 };
    if qs.v.is_empty() || rep.quad_share < qp.min_share {
        rep.fallback_faces = nf;
        return Vec::new();
    }
    let nv = t.pos.len();
    let vq = vert_quads(nv, &qs);
    // extraordinary vertices and the motorcycle graph
    let mut cut: std::collections::BTreeSet<(u32, u32)> = std::collections::BTreeSet::new();
    for q in 0..qs.v.len() {
        for s in 0..4 {
            if qs.adj[q][s] == NONE {
                cut.insert(ek(qs.v[q][s], qs.v[q][(s + 1) % 4]));
            }
        }
    }
    let mut visited = vec![usize::MAX; nv]; // step at which a trail reached the vertex
    let mut bikes: Vec<(u32, u32)> = Vec::new(); // (at, next)
    let mut verts: Vec<u32> = qs.v.iter().flatten().copied().collect();
    verts.sort_unstable();
    verts.dedup();
    for &v in &verts {
        let nq = vq.of(v).len();
        let extra = if vq.border[v as usize] { nq > 2 } else { nq != 4 || nbrs(&qs, &vq, v).len() != 4 };
        if !extra {
            continue;
        }
        rep.extraordinary += 1;
        visited[v as usize] = 0;
        for u in nbrs(&qs, &vq, v) {
            if !cut.contains(&ek(v, u)) {
                bikes.push((v, u));
            }
        }
    }
    rep.trails = bikes.len();
    let max_steps = 4 * qs.v.len() + 8;
    let mut step = 0usize;
    while !bikes.is_empty() && step < max_steps {
        crate::progress::checkpoint();
        step += 1;
        // head-on on one edge: both stop (the edge is a trail)
        let mut moving: Vec<(u32, u32)> = Vec::new();
        let mut keys: Vec<((u32, u32), usize)> = bikes.iter().enumerate().map(|(i, &(a, b))| (ek(a, b), i)).collect();
        keys.sort_unstable();
        let mut stop = vec![false; bikes.len()];
        for w in keys.windows(2) {
            if w[0].0 == w[1].0 {
                stop[w[0].1] = true;
                stop[w[1].1] = true;
            }
        }
        for (i, &(a, b)) in bikes.iter().enumerate() {
            cut.insert(ek(a, b));
            if !stop[i] {
                moving.push((a, b));
            }
        }
        // arrivals: a vertex reached before stops the bike; same-step arrivals: the first (lowest index) continues
        let mut next_bikes = Vec::new();
        for &(a, b) in &moving {
            let x = b as usize;
            if visited[x] != usize::MAX && visited[x] < step {
                continue;
            }
            if visited[x] == step {
                continue;
            }
            visited[x] = step;
            if regular_interior(&qs, &vq, b) {
                if let Some(nx) = straight(&qs, &vq, a, b) {
                    if !cut.contains(&ek(b, nx)) {
                        next_bikes.push((b, nx));
                    }
                }
            }
        }
        bikes = next_bikes;
    }
    // patches; a patch that is not an embedded grid (a tube) gets an extra straight cut (bounded rounds)
    let mut pats = patches(&qs, &cut, None);
    for _round in 0..6 {
        let mut changed = false;
        for pt in &pats {
            if grid(&qs, pt).is_some() {
                continue;
            }
            // trace from a vertex of the patch on a cut, inward, until a cut vertex (or the start) is reached
            let mut on_cut = vec![false; nv];
            for &(a, b) in &cut {
                on_cut[a as usize] = true;
                on_cut[b as usize] = true;
            }
            let mut traced = false;
            // prefer a side leaving a cut vertex inward (a ruling across a tube), else any uncut side (a ring)
            let mut seeds: Vec<(bool, u32, u32)> = Vec::new();
            for &q in pt {
                let qv = qs.v[q as usize];
                for s in 0..4 {
                    let (a, b) = (qv[s], qv[(s + 1) % 4]);
                    if !cut.contains(&ek(a, b)) {
                        seeds.push((!(on_cut[a as usize] && !on_cut[b as usize]), a, b));
                    }
                }
            }
            seeds.sort_unstable();
            if let Some(&(_, a, b)) = seeds.first() {
                {
                    // start at a (any vertex) and walk through b
                    let (mut u, mut v) = (a, b);
                    let mut path = vec![ek(u, v)];
                    for _ in 0..qs.v.len() * 4 + 4 {
                        if on_cut[v as usize] || v == a || !regular_interior(&qs, &vq, v) {
                            break;
                        }
                        let Some(w) = straight(&qs, &vq, u, v) else { break };
                        path.push(ek(v, w));
                        u = v;
                        v = w;
                    }
                    for e in path {
                        cut.insert(e);
                    }
                    traced = true;
                }
            }
            changed |= traced;
        }
        if !changed {
            break;
        }
        pats = patches(&qs, &cut, None);
    }
    rep.patches = pats.len();
    // rectify; split failures along the middle loop
    let mut ready: Vec<(Vec<u32>, Solved)> = Vec::new();
    let mut fallback_quads: Vec<u32> = Vec::new();
    let mut stack: Vec<Vec<u32>> = pats.into_iter().rev().collect();
    let mut guard = 0usize;
    let n_quads = qs.v.len();
    let mut placed = 0usize;
    while let Some(pt) = stack.pop() {
        crate::progress::tick(placed.min(n_quads), n_quads);
        guard += 1;
        if guard > 8 * qs.v.len() + 16 {
            fallback_quads.extend(pt);
            fallback_quads.extend(stack.drain(..).flatten());
            break;
        }
        let Some(c) = grid(&qs, &pt) else {
            fallback_quads.extend(pt);
            continue;
        };
        if let Some(s) = rectify(t, &qs, &pt, &c, p) {
            placed += pt.len();
            ready.push((pt, s));
            continue;
        }
        match halve(&qs, &pt, &c) {
            Some((a, b)) => {
                rep.splits += 1;
                stack.push(b);
                stack.push(a);
            }
            None => fallback_quads.extend(pt),
        }
    }
    // merge neighbouring patches whose union is a full rectangle grid within the bounds
    if qp.merge {
        let mut pid = vec![NONE; qs.v.len()];
        for (i, (pt, _)) in ready.iter().enumerate() {
            for &q in pt {
                pid[q as usize] = i as u32;
            }
        }
        let mut slots: Vec<Option<(Vec<u32>, Solved)>> = ready.into_iter().map(Some).collect();
        let mut failed: std::collections::BTreeSet<(u32, u32)> = std::collections::BTreeSet::new();
        for _pass in 0..64 {
            crate::progress::checkpoint();
            let mut shared: Vec<((u32, u32), usize)> = Vec::new();
            for (q, &a) in pid.iter().enumerate() {
                if a == NONE {
                    continue;
                }
                for &r in &qs.adj[q] {
                    if r == NONE || pid[r as usize] == NONE || pid[r as usize] == a {
                        continue;
                    }
                    let b = pid[r as usize];
                    shared.push(((a.min(b), a.max(b)), 1));
                }
            }
            shared.sort_unstable();
            let mut pairs: Vec<(usize, u32, u32)> = Vec::new();
            let mut i = 0;
            while i < shared.len() {
                let mut j = i;
                while j < shared.len() && shared[j].0 == shared[i].0 {
                    j += 1;
                }
                let (a, b) = shared[i].0;
                if !failed.contains(&(a, b)) {
                    pairs.push((j - i, a, b));
                }
                i = j;
            }
            pairs.sort_by(|x, y| y.0.cmp(&x.0).then((x.1, x.2).cmp(&(y.1, y.2))));
            let mut used = vec![false; slots.len()];
            let mut any = false;
            for (_, a, b) in pairs {
                if used[a as usize] || used[b as usize] {
                    continue;
                }
                let (pa, pb) = (&slots[a as usize].as_ref().expect("live").0, &slots[b as usize].as_ref().expect("live").0);
                let mut u: Vec<u32> = pa.iter().chain(pb.iter()).copied().collect();
                u.sort_unstable();
                let ok = grid(&qs, &u).and_then(|c| {
                    let (i0, i1) = c.values().fold((i64::MAX, i64::MIN), |m, x| (m.0.min(x.0), m.1.max(x.0)));
                    let (j0, j1) = c.values().fold((i64::MAX, i64::MIN), |m, x| (m.0.min(x.1), m.1.max(x.1)));
                    // a full rectangle only (with rect_only)
                    if qp.rect_only && ((i1 - i0) * (j1 - j0)) as usize != u.len() {
                        return None;
                    }
                    rectify(t, &qs, &u, &c, p)
                });
                match ok {
                    Some(s) => {
                        used[a as usize] = true;
                        used[b as usize] = true;
                        for &q in &u {
                            pid[q as usize] = a;
                        }
                        slots[a as usize] = Some((u, s));
                        slots[b as usize] = None;
                        failed.retain(|&(x, y)| x != a && y != a && x != b && y != b);
                        rep.merges += 1;
                        any = true;
                    }
                    None => {
                        failed.insert((a, b));
                    }
                }
            }
            if !any {
                break;
            }
        }
        ready = slots.into_iter().flatten().collect();
    }
    let mut out = Vec::with_capacity(ready.len());
    for (_, s) in ready {
        rep.charts += 1;
        rep.faces += s.cm.faces.len();
        for &f in &s.cm.faces {
            free[f as usize] = false;
        }
        out.push(s);
    }
    rep.fallback_faces = free.iter().filter(|&&x| x).count();
    debug_assert!(fallback_quads.iter().all(|&q| qs.f[q as usize].iter().all(|&f| free[f as usize])));
    out
}
