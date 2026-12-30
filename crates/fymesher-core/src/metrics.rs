//! Mesh quality metrics: the numbers the bench (docs/DESIGN.md §metrics) reports for every remesh.

use crate::bvh::Bvh;
use crate::halfedge::topology_report;
use crate::math::*;
use crate::mesh::TriMesh;
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct Quality {
    pub vertices: usize,
    pub faces: usize,
    pub edge_mean: f64,
    /// Edge-length coefficient of variation (std / mean): isotropy.
    pub edge_cv: f64,
    pub min_angle_deg: f64,
    /// Share of triangles whose smallest angle is under 30 degrees.
    pub frac_angle_below_30: f64,
    /// Share of interior vertices with valence != 6 (boundary: != 4).
    pub frac_irregular: f64,
    pub closed_manifold: bool,
    pub components: usize,
}

pub fn quality(m: &TriMesh) -> Quality {
    let edges = m.edges();
    let lens: Vec<f64> = edges.iter().map(|&(a, b)| dist(m.positions[a as usize], m.positions[b as usize])).collect();
    let n = lens.len().max(1) as f64;
    let mean = lens.iter().sum::<f64>() / n;
    let var = lens.iter().map(|l| (l - mean) * (l - mean)).sum::<f64>() / n;
    let mut min_angle = 180.0f64;
    let mut below = 0usize;
    for f in 0..m.n_faces() {
        let (a, b, c) = m.tri(f);
        let ang = |p: V3, q: V3, r: V3| {
            let (u, v) = (normalize(sub(q, p)), normalize(sub(r, p)));
            if norm2(u) == 0.0 || norm2(v) == 0.0 {
                // a zero-length side (all three corners coincide) has no angle: 0, as `tri_min_angle_deg` says, not
                // the 90 deg a zero dot product would give
                return 0.0;
            }
            dot(u, v).clamp(-1.0, 1.0).acos().to_degrees()
        };
        let mn = ang(a, b, c).min(ang(b, c, a)).min(ang(c, a, b));
        min_angle = min_angle.min(mn);
        if mn < 30.0 {
            below += 1;
        }
    }
    let rep = topology_report(m);
    // valence via edge counts; boundary vertices via boundary-edge incidence
    let mut val = vec![0u32; m.n_verts()];
    for &(a, b) in &edges {
        val[a as usize] += 1;
        val[b as usize] += 1;
    }
    let mut ecount = std::collections::HashMap::new();
    for t in &m.triangles {
        for i in 0..3 {
            *ecount.entry(crate::mesh::ekey(t[i], t[(i + 1) % 3])).or_insert(0u32) += 1;
        }
    }
    let mut bnd = vec![false; m.n_verts()];
    for (&(a, b), &c) in &ecount {
        if c == 1 {
            bnd[a as usize] = true;
            bnd[b as usize] = true;
        }
    }
    let used: Vec<usize> = (0..m.n_verts()).filter(|&v| val[v] > 0).collect();
    let irregular = used.iter().filter(|&&v| val[v] != if bnd[v] { 4 } else { 6 }).count();
    Quality {
        vertices: m.n_verts(),
        faces: m.n_faces(),
        edge_mean: mean,
        edge_cv: if mean > 0.0 { var.sqrt() / mean } else { 0.0 },
        min_angle_deg: if m.n_faces() > 0 { min_angle } else { 0.0 },
        frac_angle_below_30: below as f64 / m.n_faces().max(1) as f64,
        frac_irregular: irregular as f64 / used.len().max(1) as f64,
        closed_manifold: rep.closed_manifold,
        components: rep.components,
    }
}

/// Two-sided Hausdorff + mean distance, sampled at vertices and face centroids, in mesh units.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Distance {
    pub hausdorff: f64,
    pub mean_a_to_b: f64,
    pub mean_b_to_a: f64,
}

fn one_sided(a: &TriMesh, b: &Bvh) -> (f64, f64) {
    let mut mx = 0.0f64;
    let mut sum = 0.0;
    let mut n = 0usize;
    let mut probe = |p: V3| {
        let d = b.closest(p).map(|h| h.dist2.sqrt()).unwrap_or(f64::INFINITY);
        mx = mx.max(d);
        sum += d;
        n += 1;
    };
    for p in &a.positions {
        probe(*p);
    }
    for f in 0..a.n_faces() {
        let (x, y, z) = a.tri(f);
        probe(scale(add(add(x, y), z), 1.0 / 3.0));
    }
    (mx, sum / n.max(1) as f64)
}

pub fn distance(a: &TriMesh, b: &TriMesh) -> Distance {
    let (ba, bb) = (Bvh::from_mesh(a), Bvh::from_mesh(b));
    let (h1, m1) = one_sided(a, &bb);
    let (h2, m2) = one_sided(b, &ba);
    Distance { hausdorff: h1.max(h2), mean_a_to_b: m1, mean_b_to_a: m2 }
}

/// Distance statistics of one direction.
#[derive(Clone, Debug, Default, Serialize)]
pub struct OneWay {
    pub max: f64,
    pub mean: f64,
    pub p99: f64,
    pub rms: f64,
    pub n: usize,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct DenseDistance {
    pub hausdorff: f64,
    /// Reference -> candidate (how much of the reference the candidate misses).
    pub ref_to_cand: OneWay,
    /// Candidate -> reference (how far the candidate strays).
    pub cand_to_ref: OneWay,
}

fn one_way_samples(src: &TriMesh, dst: &Bvh, n: usize, seed: u64) -> OneWay {
    use rayon::prelude::*;
    let mut pts: Vec<V3> = crate::quad::refit::sample_surface(src, n, seed).into_iter().map(|x| x.0).collect();
    if src.n_verts() <= 4 * n {
        pts.extend(src.positions.iter().copied());
    }
    let mut d: Vec<f64> = pts.par_iter().map(|p| dst.closest(*p).map(|h| h.dist2.sqrt()).unwrap_or(f64::INFINITY)).collect();
    // total_cmp: a NaN distance (non-finite input) sorts last instead of panicking in partial_cmp().unwrap()
    d.sort_by(|a, b| a.total_cmp(b));
    let k = d.len().max(1);
    OneWay {
        max: d.last().copied().unwrap_or(0.0),
        mean: d.iter().sum::<f64>() / k as f64,
        p99: d.get(((k as f64) * 0.99) as usize).copied().unwrap_or(0.0),
        rms: (d.iter().map(|x| x * x).sum::<f64>() / k as f64).sqrt(),
        n: d.len(),
    }
}

/// Dense, symmetric distance: `samples` area samples of each surface (plus the candidate's vertices) against the other.
pub fn dense_distance(reference: &TriMesh, candidate: &TriMesh, samples: usize) -> DenseDistance {
    let (br, bc) = (Bvh::from_mesh(reference), Bvh::from_mesh(candidate));
    let r2c = one_way_samples(reference, &bc, samples, 11);
    let c2r = one_way_samples(candidate, &br, samples, 13);
    DenseDistance { hausdorff: r2c.max.max(c2r.max), ref_to_cand: r2c, cand_to_ref: c2r }
}

// =====================================================================================================================
// FYM-L2a: the benchmark's metrics (`fymesher bench-score`, docs/design/ROUTER_v02.md 5.3; units and truth types 5.4).
//
// Everything below is deterministic: samples are hashed from (seed, index) one by one, per-sample work runs in parallel
// and is collected in index order, and every sum / sort runs sequentially in that order, so 1 and 16 threads give the
// same bits (tests/bench_metrics.rs).
// =====================================================================================================================

use crate::visibility::{face_visibility, hidden_share, view_directions, VisParams};

#[inline]
fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn unit01(h: u64) -> f64 {
    (h >> 11) as f64 / (1u64 << 53) as f64
}

/// The face-area table of the area-uniform sampler (running sum in face order).
#[derive(Clone, Debug)]
pub struct AreaCdf {
    cdf: Vec<f64>,
    total: f64,
    /// The last face with positive area (a draw that rounds up to `total` lands here, never on a zero-area face).
    last: usize,
}

impl AreaCdf {
    pub fn new(m: &TriMesh) -> Self {
        let mut cdf = Vec::with_capacity(m.n_faces());
        let (mut acc, mut last) = (0.0f64, 0usize);
        for f in 0..m.n_faces() {
            let a = m.face_area(f);
            if a > 0.0 {
                acc += a;
                last = f;
            }
            cdf.push(acc);
        }
        AreaCdf { cdf, total: acc, last }
    }
    /// Total area (0 when every face is degenerate: then there are no samples).
    pub fn total(&self) -> f64 {
        self.total
    }
    /// Sample `i` of stream `seed`: (point, face, barycentric weights of the face's corners). Every sample is hashed
    /// from (seed, i) on its own, so any subset can be drawn in any order (in parallel) with the same result. A face
    /// is picked with probability area / total (zero-area faces never), the point uniformly on it. None when the
    /// total area is not > 0.
    pub fn sample(&self, m: &TriMesh, seed: u64, i: u64) -> Option<(V3, u32, [f64; 3])> {
        if !(self.total > 0.0 && self.total.is_finite()) {
            return None;
        }
        let h0 = mix64(seed ^ mix64(i.wrapping_add(0x4C32_6153))); // "L2aS"
        let (h1, h2) = (mix64(h0), mix64(h0 ^ 0x5555));
        let r = unit01(h0) * self.total;
        // first face whose running sum is > r: a zero-area face repeats its predecessor's sum and is never picked
        let f = self.cdf.partition_point(|&c| c <= r).min(self.last);
        let (a, b, c) = m.tri(f);
        let (mut u, mut v) = (unit01(h1), unit01(h2));
        if u + v > 1.0 {
            u = 1.0 - u;
            v = 1.0 - v;
        }
        let p = add(a, add(scale(sub(b, a), u), scale(sub(c, a), v)));
        Some((p, f as u32, [1.0 - u - v, u, v]))
    }
}

/// `n` area-uniform samples of `m` with the face each lies on (ROUTER_v02 5.3 "sampler"; deterministic in `seed`,
/// empty when `m` has no area). `quad::refit::sample_surface` is a different stream and stays as it is.
pub fn sample_surface_faces(m: &TriMesh, n: usize, seed: u64) -> Vec<(V3, u32)> {
    let cdf = AreaCdf::new(m);
    (0..n as u64).map_while(|i| cdf.sample(m, seed, i).map(|(p, f, _)| (p, f))).collect()
}

/// Weighted quantile: the smallest value whose cumulative weight (values ascending, `total_cmp`, ties in input order)
/// reaches `q` x the total weight. NaN when the total weight is not > 0.
pub fn weighted_quantile(vals: &[(f64, f64)], q: f64) -> f64 {
    let mut v: Vec<(f64, f64)> = vals.iter().copied().filter(|x| x.1 > 0.0).collect();
    let tot: f64 = v.iter().map(|x| x.1).sum();
    if tot.is_nan() || tot <= 0.0 {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.0.total_cmp(&b.0)); // stable: ties keep input order (deterministic sums)
    let goal = q * tot;
    let mut acc = 0.0;
    for &(x, w) in &v {
        acc += w;
        if acc >= goal {
            return x;
        }
    }
    v.last().map(|x| x.0).unwrap_or(f64::NAN)
}

/// Sum(w x) / sum(w) in input order (entries with w <= 0 ignored); NaN when sum(w) is not > 0.
pub fn weighted_mean(vals: &[(f64, f64)]) -> f64 {
    let (mut s, mut ws) = (0.0f64, 0.0f64);
    for &(x, w) in vals {
        if w > 0.0 {
            s += w * x;
            ws += w;
        }
    }
    if ws > 0.0 {
        s / ws
    } else {
        f64::NAN
    }
}

#[inline]
fn angle_deg(a: V3, b: V3) -> f64 {
    dot(a, b).clamp(-1.0, 1.0).acos().to_degrees()
}

/// A closest-point / ray target: the BVH over the faces with positive area (a zero-area face has no normal), with the
/// map back to face ids, and every face's unit normal.
struct Target {
    bvh: Bvh,
    ids: Vec<u32>,
    normals: Vec<V3>,
}

impl Target {
    fn new(m: &TriMesh) -> Self {
        let ids: Vec<u32> = (0..m.n_faces()).filter(|&f| m.face_area(f) > 0.0).map(|f| f as u32).collect();
        let tris = ids.iter().map(|&f| m.triangles[f as usize]).collect();
        let normals = (0..m.n_faces()).map(|f| m.face_normal(f)).collect();
        Target { bvh: Bvh::from_parts(m.positions.clone(), tris), ids, normals }
    }
    /// (distance, closest face id)
    fn closest(&self, p: V3) -> (f64, u32) {
        let (d, g, _) = self.closest_point(p);
        (d, g)
    }
    /// (distance, closest face id, closest point)
    fn closest_point(&self, p: V3) -> (f64, u32, V3) {
        match self.bvh.closest(p) {
            Some(h) if h.prim != u32::MAX => (h.dist2.sqrt(), self.ids[h.prim as usize], h.point),
            _ => (f64::INFINITY, u32::MAX, p),
        }
    }
}

/// Per corner (face, corner) the area-weighted normal of the faces at that vertex whose normal is within `split_deg`
/// of the face's own normal (smoothing groups split at creases sharper than `split_deg`); the face normal when that
/// sum vanishes. This is the shading normal a baker interpolates (5.3 "bake proxy").
pub fn corner_normals(m: &TriMesh, split_deg: f64) -> Vec<[V3; 3]> {
    let nv = m.n_verts();
    let mut start = vec![0u32; nv + 1];
    for t in &m.triangles {
        for &v in t {
            start[v as usize + 1] += 1;
        }
    }
    for i in 0..nv {
        start[i + 1] += start[i];
    }
    let mut fill = start.clone();
    let mut vf = vec![0u32; m.triangles.len() * 3];
    for (f, t) in m.triangles.iter().enumerate() {
        for &v in t {
            vf[fill[v as usize] as usize] = f as u32;
            fill[v as usize] += 1;
        }
    }
    let raw: Vec<V3> = (0..m.n_faces()).map(|f| {
        let (a, b, c) = m.tri(f);
        tri_normal_raw(a, b, c)
    }).collect();
    let unit: Vec<V3> = raw.iter().map(|n| normalize(*n)).collect();
    let cs = split_deg.to_radians().cos();
    m.triangles
        .iter()
        .enumerate()
        .map(|(f, t)| {
            let nf = unit[f];
            let mut out = [nf; 3];
            for (k, &v) in t.iter().enumerate() {
                let mut s = [0.0; 3];
                for &g in &vf[start[v as usize] as usize..start[v as usize + 1] as usize] {
                    if dot(unit[g as usize], nf) >= cs {
                        s = add(s, raw[g as usize]);
                    }
                }
                let n = normalize(s);
                out[k] = if norm2(n) > 0.0 { n } else { nf };
            }
            out
        })
        .collect()
}

/// The orthographic pixel frame of one silhouette view: pixel (i, j) has its centre at u0 + (i + 0.5) px along `t`
/// and v0 + (j + 0.5) px along `b`; `t`, `b` and the view direction form an orthonormal frame.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct SilFrame {
    pub dir: V3,
    pub t: V3,
    pub b: V3,
    pub u0: f64,
    pub v0: f64,
    pub px: f64,
    pub width: usize,
}

fn frame_axes(n: V3) -> (V3, V3) {
    let a = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let t = normalize(cross(n, a));
    (t, cross(n, t))
}

/// The frame of view `dir` for the box [lo, hi] (the REFERENCE's box, so every candidate is drawn in the same frame):
/// a square of side (1 + 2 margin) x the larger extent of the box's projection, centred on it, `width` pixels wide.
pub fn sil_frame(lo: V3, hi: V3, dir: V3, width: usize, margin: f64) -> SilFrame {
    let n = normalize(dir);
    let (t, b) = frame_axes(n);
    let (mut ul, mut uh, mut vl, mut vh) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for k in 0..8 {
        let c = [if k & 1 == 0 { lo[0] } else { hi[0] }, if k & 2 == 0 { lo[1] } else { hi[1] }, if k & 4 == 0 { lo[2] } else { hi[2] }];
        let (u, v) = (dot(c, t), dot(c, b));
        ul = ul.min(u);
        uh = uh.max(u);
        vl = vl.min(v);
        vh = vh.max(v);
    }
    let mut side = (uh - ul).max(vh - vl) * (1.0 + 2.0 * margin);
    if !(side > 0.0 && side.is_finite()) {
        side = 1.0;
    }
    let width = width.max(1);
    SilFrame { dir: n, t, b, u0: 0.5 * (ul + uh) - 0.5 * side, v0: 0.5 * (vl + vh) - 0.5 * side, px: side / width as f64, width }
}

/// Orthographic coverage mask of `m` in frame `f` (row-major, index j * width + i): a pixel is set when its centre
/// lies in the projection of some face (edges included). Faces whose projection has zero area cover nothing.
pub fn silhouette_mask(m: &TriMesh, f: &SilFrame) -> Vec<bool> {
    let w = f.width;
    let mut mask = vec![false; w * w];
    let proj: Vec<[f64; 2]> = m.positions.iter().map(|p| [(dot(*p, f.t) - f.u0) / f.px, (dot(*p, f.b) - f.v0) / f.px]).collect();
    let cr = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    let wf = w as f64;
    for t in &m.triangles {
        let (a, b, c) = (proj[t[0] as usize], proj[t[1] as usize], proj[t[2] as usize]);
        let area2 = cr(a, b, c);
        if area2 == 0.0 || !area2.is_finite() {
            continue;
        }
        let s = area2.signum();
        let (xl, xh) = (a[0].min(b[0]).min(c[0]), a[0].max(b[0]).max(c[0]));
        let (yl, yh) = (a[1].min(b[1]).min(c[1]), a[1].max(b[1]).max(c[1]));
        // pixel centres i + 0.5 in [xl, xh]
        let (il, ih) = ((xl - 0.5).ceil().max(0.0), (xh - 0.5).floor().min(wf - 1.0));
        let (jl, jh) = ((yl - 0.5).ceil().max(0.0), (yh - 0.5).floor().min(wf - 1.0));
        if !(il <= ih && jl <= jh) {
            continue;
        }
        for j in jl as usize..=jh as usize {
            let y = j as f64 + 0.5;
            for i in il as usize..=ih as usize {
                let q = [i as f64 + 0.5, y];
                if s * cr(a, b, q) >= 0.0 && s * cr(b, c, q) >= 0.0 && s * cr(c, a, q) >= 0.0 {
                    mask[j * w + i] = true;
                }
            }
        }
    }
    mask
}

/// Intersection over union of two masks (1 when both are empty).
pub fn mask_iou(a: &[bool], b: &[bool]) -> f64 {
    let (mut i, mut u) = (0usize, 0usize);
    for (x, y) in a.iter().zip(b) {
        i += (*x && *y) as usize;
        u += (*x || *y) as usize;
    }
    if u == 0 {
        1.0
    } else {
        i as f64 / u as f64
    }
}

/// Boundary pixels of a mask: set pixels with an unset 4-neighbour or on the frame's edge.
pub fn mask_boundary(m: &[bool], w: usize) -> Vec<bool> {
    let mut out = vec![false; m.len()];
    for j in 0..w {
        for i in 0..w {
            if !m[j * w + i] {
                continue;
            }
            let edge = i == 0 || j == 0 || i + 1 == w || j + 1 == w;
            out[j * w + i] = edge || !m[j * w + i - 1] || !m[j * w + i + 1] || !m[(j - 1) * w + i] || !m[(j + 1) * w + i];
        }
    }
    out
}

/// 1-D squared distance transform (Felzenszwalb & Huttenlocher 2012, lower envelope of parabolas).
fn edt_1d(f: &[f64], out: &mut [f64], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    let par = |q: usize, p: usize| ((f[q] + (q * q) as f64) - (f[p] + (p * p) as f64)) / (2.0 * (q as f64 - p as f64));
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    for q in 1..n {
        let mut s = par(q, v[k]);
        // z[0] = -inf stops the walk at k = 0 (every f is finite)
        while s <= z[k] {
            k -= 1;
            s = par(q, v[k]);
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }
    k = 0;
    for (q, o) in out.iter_mut().enumerate().take(n) {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let p = v[k];
        *o = (q as f64 - p as f64).powi(2) + f[p];
    }
}

/// Exact squared Euclidean distance (pixels^2) from every pixel to the nearest set pixel of `feat` (a large value
/// when `feat` is empty).
pub fn edt2(feat: &[bool], w: usize) -> Vec<f64> {
    const BIG: f64 = 1e20;
    let mut g: Vec<f64> = feat.iter().map(|&x| if x { 0.0 } else { BIG }).collect();
    let (mut f, mut o, mut v, mut z) = (vec![0.0; w], vec![0.0; w], vec![0usize; w], vec![0.0; w + 1]);
    for i in 0..w {
        for j in 0..w {
            f[j] = g[j * w + i];
        }
        edt_1d(&f, &mut o, &mut v, &mut z);
        for j in 0..w {
            g[j * w + i] = o[j];
        }
    }
    for j in 0..w {
        f.copy_from_slice(&g[j * w..(j + 1) * w]);
        edt_1d(&f, &mut o, &mut v, &mut z);
        g[j * w..(j + 1) * w].copy_from_slice(&o);
    }
    g
}

/// Symmetric chamfer distance (pixels) between the boundary pixels of masks `a` and `b`: the mean over a's boundary
/// of the distance to b's nearest boundary pixel and vice versa, averaged. 0 when both are empty; the frame's
/// diagonal (width x sqrt 2) when only one is.
pub fn contour_chamfer(a: &[bool], b: &[bool], w: usize) -> f64 {
    let (ba, bb) = (mask_boundary(a, w), mask_boundary(b, w));
    let (na, nb) = (ba.iter().filter(|x| **x).count(), bb.iter().filter(|x| **x).count());
    match (na, nb) {
        (0, 0) => return 0.0,
        (0, _) | (_, 0) => return w as f64 * std::f64::consts::SQRT_2,
        _ => {}
    }
    let (da, db) = (edt2(&ba, w), edt2(&bb, w));
    let dir = |from: &[bool], to: &[f64], n: usize| from.iter().zip(to).filter(|x| *x.0).map(|x| x.1.sqrt()).sum::<f64>() / n as f64;
    0.5 * (dir(&ba, &db, na) + dir(&bb, &da, nb))
}

/// Parameters of [`bench_score`] (defaults = ROUTER_v02 5.3).
#[derive(Clone, Debug, Serialize)]
pub struct BenchParams {
    /// Area samples per surface and direction.
    pub samples: usize,
    /// Seed of the sample streams.
    pub seed: u64,
    /// The reference visibility (default `VisParams`: 64 directions); the silhouette views are its 32 unique
    /// directions (one of each antipodal pair).
    pub vis: VisParams,
    /// `w` at or above which a sample counts as visible for the thresholded columns (`HIDDEN_THRESHOLDS[1]`).
    pub vis_threshold: f64,
    /// Silhouette mask width and height in pixels.
    pub sil_width: usize,
    /// Margin around the reference's projected box, as a share of its larger extent, per side.
    pub sil_margin: f64,
    /// Bake cage offset as a share of `d`.
    pub cage_rel: f64,
    /// Smoothing groups of the candidate split at face normals further apart than this (degrees).
    pub smooth_split_deg: f64,
    /// A bake hit whose normal is further than this from the reference normal at the closest point is "wrong sheet".
    pub wrong_sheet_deg: f64,
}

impl Default for BenchParams {
    fn default() -> Self {
        BenchParams {
            samples: 200_000,
            seed: 1,
            vis: VisParams::default(),
            vis_threshold: crate::visibility::HIDDEN_THRESHOLDS[1],
            sil_width: 512,
            sil_margin: 0.05,
            cage_rel: 0.02,
            smooth_split_deg: 60.0,
            wrong_sheet_deg: 60.0,
        }
    }
}

/// Typed status of a candidate. For anything but `Ok` the metrics computed for that candidate are blank, not an
/// error: the `f64` metrics are NaN, the optional ones (`manifold`, `watertight`, `components_out`,
/// `pinch_vertices`, `boundary_edges`) are `None`, both serialize as JSON null, and `bake_calibrated` is false.
/// This does not promise that every input becomes a row: reference / design / index validation errors may come first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateStatus {
    Ok,
    /// 0 faces.
    Empty,
    /// A vertex with a NaN / infinite coordinate or one beyond the f32 range (|x| > 3.4e38).
    NonFinite,
    /// Every face has zero area (no surface to sample).
    ZeroArea,
}

/// The candidate's status (the order of the checks: empty, non-finite, zero area).
pub fn candidate_status(m: &TriMesh) -> CandidateStatus {
    if m.n_faces() == 0 {
        CandidateStatus::Empty
    } else if m.positions.iter().any(|q| q.iter().any(|x| !x.is_finite() || x.abs() > f32::MAX as f64)) {
        CandidateStatus::NonFinite
    } else if AreaCdf::new(m).total() > 0.0 {
        CandidateStatus::Ok
    } else {
        CandidateStatus::ZeroArea
    }
}

/// One direction of the two-sided distance (all distances divided by `d`).
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Direction {
    /// Area samples.
    pub samples: usize,
    /// Vertices added to the maxima (all used vertices when there are at most 4 x samples, else none).
    pub vertices: usize,
    /// Sum of the samples' weights `w` (0: nothing visible).
    pub weight_sum: f64,
    pub mean_vis: f64,
    pub p99_vis: f64,
    /// Max over samples and vertices with `w >= vis_threshold`.
    pub max_vis: f64,
    pub mean_all: f64,
    pub p99_all: f64,
    pub max_all: f64,
    /// P99 over the samples with `w >= vis_threshold` (unweighted).
    pub p99_thr: f64,
}

impl Direction {
    fn nan() -> Self {
        let n = f64::NAN;
        Direction { mean_vis: n, p99_vis: n, max_vis: n, mean_all: n, p99_all: n, max_all: n, p99_thr: n, ..Default::default() }
    }
}

/// Silhouette numbers of one view.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ViewScore {
    pub dir: V3,
    pub iou: f64,
    pub contour_px: f64,
    pub reference_pixels: usize,
    pub candidate_pixels: usize,
}

/// Counts behind the bake proxy.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct BakeCounts {
    pub rays: usize,
    pub miss: usize,
    pub wrong: usize,
    pub ok: usize,
    /// The cage offset used (mesh units).
    pub cage: f64,
}

/// The metric columns (names as in the CSV of ROUTER_v02 5.1). Distances are divided by `d`; `f64` columns are NaN and
/// optional columns `None` (both JSON null) when the candidate's status is not `ok`; an `f64` column with nothing
/// to average is also NaN.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct BenchMetrics {
    pub mean_vis: f64,
    pub p99_vis: f64,
    pub haus_vis: f64,
    pub mean_all: f64,
    pub p99_all: f64,
    pub haus_all: f64,
    pub normal_dev_vis_deg: f64,
    pub normal_dev_vis_p95_deg: f64,
    pub back_facing_vis_share: f64,
    pub sil_iou_mean: f64,
    pub sil_iou_min: f64,
    pub sil_contour_px_mean: f64,
    pub sil_contour_px_max: f64,
    pub bake_miss_share: f64,
    pub bake_wrong_share: f64,
    pub bake_normal_err_deg: f64,
    /// Always false until the Blender calibration (5.3) exists.
    pub bake_calibrated: bool,
    pub dev_out_p99: f64,
    pub dev_out_max: f64,
    pub dev_in_p99: f64,
    pub dev_in_max: f64,
    pub hidden_tri_share: f64,
    pub hidden_area_share: f64,
    pub sliver_area_share: f64,
    pub sliver_tri_share: f64,
    pub area_out: f64,
    pub area_ratio: f64,
    pub component_coverage: f64,
    pub manifold: Option<bool>,
    pub watertight: Option<bool>,
    pub components_out: Option<usize>,
    pub pinch_vertices: Option<usize>,
    pub boundary_edges: Option<usize>,
}

impl BenchMetrics {
    fn nan() -> Self {
        let n = f64::NAN;
        BenchMetrics {
            mean_vis: n, p99_vis: n, haus_vis: n, mean_all: n, p99_all: n, haus_all: n, normal_dev_vis_deg: n,
            normal_dev_vis_p95_deg: n, back_facing_vis_share: n, sil_iou_mean: n, sil_iou_min: n,
            sil_contour_px_mean: n, sil_contour_px_max: n, bake_miss_share: n, bake_wrong_share: n,
            bake_normal_err_deg: n, bake_calibrated: false, dev_out_p99: n, dev_out_max: n, dev_in_p99: n,
            dev_in_max: n, hidden_tri_share: n, hidden_area_share: n, sliver_area_share: n, sliver_tri_share: n,
            area_out: n, area_ratio: n, component_coverage: n, manifold: None, watertight: None,
            components_out: None, pinch_vertices: None, boundary_edges: None,
        }
    }
}

/// The result of [`bench_score`].
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct BenchScore {
    pub status: CandidateStatus,
    /// `input` (metrics against the reference) or `design` (against the design mesh; `dev_*` against the reference).
    pub truth: &'static str,
    /// The unit of every distance: the truth mesh's bounding-box diagonal (of the vertices its faces use).
    pub d: f64,
    pub candidate_faces: usize,
    pub candidate_vertices: usize,
    pub metrics: BenchMetrics,
    pub truth_to_candidate: Direction,
    pub candidate_to_truth: Direction,
    pub bake: BakeCounts,
    pub views: Vec<ViewScore>,
}

fn used_bbox(m: &TriMesh) -> (V3, V3) {
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for t in &m.triangles {
        for &v in t {
            let q = m.positions[v as usize];
            for k in 0..3 {
                lo[k] = lo[k].min(q[k]);
                hi[k] = hi[k].max(q[k]);
            }
        }
    }
    (lo, hi)
}

fn check_truth(what: &str, m: &TriMesh) -> crate::Result<()> {
    let inv = |s: String| Err(crate::Error::Invalid(s));
    if m.triangles.iter().any(|t| t.iter().any(|&v| v as usize >= m.n_verts())) {
        return inv(format!("{what}: a face references a missing vertex"));
    }
    if candidate_status(m) != CandidateStatus::Ok {
        return inv(format!("{what} is not usable as a reference ({:?}: it needs faces, finite coordinates and area > 0)", candidate_status(m)));
    }
    Ok(())
}

/// Per-sample record of one direction: (distance, w, closest face on the other mesh).
type Probe = (f64, f64, u32);

/// Samples of `src` (stream `seed`) against `dst`: distance (mesh units), `w` (from `w_of(src face, dst face)`).
fn probe_samples(src: &TriMesh, cdf: &AreaCdf, seed: u64, n: usize, dst: &Target, w_of: &(impl Fn(u32, u32) -> f64 + Sync)) -> Vec<Probe> {
    use rayon::prelude::*;
    (0..n as u64)
        .into_par_iter()
        .map(|i| match cdf.sample(src, seed, i) {
            Some((p, f, _)) => {
                let (d, g) = dst.closest(p);
                (d, w_of(f, g), g)
            }
            None => (f64::NAN, 0.0, u32::MAX),
        })
        .collect()
}

/// Used vertices of `src` against `dst` (only when there are at most 4 x `n` of them, like `dense_distance`):
/// (distance, w) with w from `w_of(vertex, dst face)`.
fn probe_vertices(src: &TriMesh, n: usize, dst: &Target, w_of: &(impl Fn(u32, u32) -> f64 + Sync)) -> Vec<(f64, f64)> {
    use rayon::prelude::*;
    let mut used = vec![false; src.n_verts()];
    for t in &src.triangles {
        for &v in t {
            used[v as usize] = true;
        }
    }
    let vs: Vec<u32> = (0..src.n_verts() as u32).filter(|&v| used[v as usize]).collect();
    if vs.len() > 4 * n {
        return Vec::new();
    }
    vs.par_iter()
        .map(|&v| {
            let (d, g) = dst.closest(src.positions[v as usize]);
            (d, w_of(v, g))
        })
        .collect()
}

/// Smallest-angle threshold (degrees) below which a candidate triangle counts as a sliver in [`bench_score`].
pub const SLIVER_ANGLE_DEG: f64 = 2.0;

/// Smallest interior angle of triangle `(a, b, c)` in degrees (0 for zero-area / degenerate triangles).
pub fn tri_min_angle_deg(a: V3, b: V3, c: V3) -> f64 {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let twice_area = norm(cross(ab, ac));
    if !twice_area.is_finite() || twice_area <= 0.0 {
        return 0.0;
    }
    let bc = sub(c, b);
    let da = dot(ab, ac);
    let db = -dot(bc, ab);
    let dc = dot(ac, bc);
    twice_area.atan2(da).min(twice_area.atan2(db)).min(twice_area.atan2(dc)).to_degrees()
}

/// `(sliver_area_share, sliver_tri_share, total_area)` of `m` for triangles with smallest angle `< min_angle_deg`.
/// Zero-area triangles count as slivers with area 0 (so they enter `sliver_tri_share` while contributing 0 to
/// `sliver_area_share`). Sums run in face order (deterministic).
pub fn sliver_shares(m: &TriMesh, min_angle_deg: f64) -> (f64, f64, f64) {
    let nf = m.n_faces();
    if nf == 0 {
        return (f64::NAN, f64::NAN, 0.0);
    }
    let (mut total_area, mut sliver_area, mut sliver_tris) = (0.0f64, 0.0f64, 0usize);
    for f in 0..nf {
        let (a, b, c) = m.tri(f);
        let area = 0.5 * norm(tri_normal_raw(a, b, c));
        total_area += area;
        if tri_min_angle_deg(a, b, c) < min_angle_deg {
            sliver_tris += 1;
            sliver_area += area;
        }
    }
    let area_share = if total_area > 0.0 { sliver_area / total_area } else { f64::NAN };
    let tri_share = sliver_tris as f64 / nf as f64;
    (area_share, tri_share, total_area)
}

/// A truth sample of weight w is fully covered when the truth face next to its nearest candidate point has at least
/// this share of w: neighbouring faces of a visible surface differ by less than 2x in `face_visibility` (a torus: at
/// most 1.23x), so a candidate on the visible surface is fully covered and scores exactly (a + b) / 2; a candidate
/// surface next to a hidden (w = 0) or nearly hidden sheet is not.
pub const COVERAGE_BAND: f64 = 0.5;

/// The part of the surface that both directions see: per truth sample (weight w) its truth-side coverage
/// c_a = min(1, w(g') / (`COVERAGE_BAND` w)), g' = the truth face closest to the sample's nearest candidate point,
/// and per candidate sample (closest truth face g) its candidate-side coverage
/// c_b = min(1, w(g) / (`COVERAGE_BAND` w_bar_a)), w_bar_a = mean w over truth samples with w > 0.
#[derive(Clone, Debug, PartialEq)]
pub struct Coverage {
    /// sum(w c_a) over the truth samples.
    pub weight_sum: f64,
    /// Mean c_b over the candidate samples (share of the candidate surface that b sees, 0..=1).
    pub cand_share: f64,
    /// sum(w c_a dist) / sum(w c_a) (distances / d; NaN when `weight_sum` is 0).
    pub mean_vis: f64,
    /// Every truth sample with w > 0 has c_a = 1 and every candidate sample has c_b = 1.
    pub full: bool,
}

/// `mean_vis` from the two directions (REV-FYM-L2a E1, REV-FYM-L2ar M1, REV-FYM-L2as). With a = truth -> candidate
/// (weight sum W_a), b = candidate -> truth, K = min(`cov.weight_sum` / W_a, `cov.cand_share`) and
/// a_cov = `cov.mean_vis`:
///   mean_vis = a + K / 2 x (b - a_cov),
/// i.e. the two-sided average on the share K that BOTH directions see (truth samples whose nearest candidate point is
/// visible-adjacent AND candidate surface share that is visible-adjacent), and the truth -> candidate distance alone
/// elsewhere (so sub-area slivers / crests cannot claim K = 1 while hiding most of the candidate next to an inner
/// sheet). Full coverage (the candidate lies on the visible surface, K = 1) gives literally (a + b) / 2. No visible
/// candidate sample or K = 0: a; no visible truth sample: b; neither: NaN.
pub fn mean_vis_two_sided(a: &Direction, b: &Direction, cov: &Coverage) -> f64 {
    match (a.weight_sum > 0.0, b.weight_sum > 0.0) {
        (true, true) if cov.full => 0.5 * (a.mean_vis + b.mean_vis),
        (true, true) if cov.weight_sum > 0.0 && cov.cand_share > 0.0 => {
            let k = (cov.weight_sum / a.weight_sum).min(cov.cand_share);
            a.mean_vis + 0.5 * k * (b.mean_vis - cov.mean_vis)
        }
        (true, _) => a.mean_vis,
        (false, true) => b.mean_vis,
        (false, false) => f64::NAN,
    }
}

fn direction(s: &[Probe], verts: &[(f64, f64)], d: f64, thr: f64) -> Direction {
    let wv: Vec<(f64, f64)> = s.iter().map(|x| (x.0 / d, x.1)).collect();
    let all: Vec<(f64, f64)> = s.iter().map(|x| (x.0 / d, 1.0)).collect();
    let thr_set: Vec<(f64, f64)> = s.iter().filter(|x| x.1 >= thr).map(|x| (x.0 / d, 1.0)).collect();
    let mx = |it: &mut dyn Iterator<Item = f64>| it.fold(f64::NAN, |a: f64, b| if a.is_nan() || b > a { b } else { a });
    Direction {
        samples: s.len(),
        vertices: verts.len(),
        weight_sum: s.iter().map(|x| x.1).sum(),
        mean_vis: weighted_mean(&wv),
        p99_vis: weighted_quantile(&wv, 0.99),
        max_vis: mx(&mut s.iter().map(|x| (x.0, x.1)).chain(verts.iter().copied()).filter(|x| x.1 >= thr).map(|x| x.0 / d)),
        mean_all: weighted_mean(&all),
        p99_all: weighted_quantile(&all, 0.99),
        max_all: mx(&mut s.iter().map(|x| x.0).chain(verts.iter().map(|x| x.0)).map(|x| x / d)),
        p99_thr: weighted_quantile(&thr_set, 0.99),
    }
}

/// The bench metrics of `candidate` (ROUTER_v02 5.3). `reference` is the item's input; `design`, when given, is the
/// truth the fidelity columns are measured against (5.4 `design` items), and the `dev_*` columns measure the candidate
/// against the reference (the input). Without `design` the reference is the truth and `dev_*` come from the same
/// samples. A candidate that is empty, non-finite or has no area gives `Ok` with that status and null metrics; a bad
/// reference / design (or bad params) is an `Err`.
pub fn bench_score(reference: &TriMesh, candidate: &TriMesh, design: Option<&TriMesh>, p: &BenchParams) -> crate::Result<BenchScore> {
    use rayon::prelude::*;
    check_truth("the reference", reference)?;
    if let Some(dm) = design {
        check_truth("the design mesh", dm)?;
    }
    if p.samples == 0 || p.sil_width == 0 {
        return Err(crate::Error::Invalid("bench_score: samples and sil_width must be >= 1".into()));
    }
    if !matches!(p.vis.views, crate::visibility::ViewSet::Sphere) {
        return Err(crate::Error::Invalid("bench_score: the reference visibility must use the full sphere (antipodal view pairs)".into()));
    }
    if candidate.triangles.iter().any(|t| t.iter().any(|&v| v as usize >= candidate.n_verts())) {
        return Err(crate::Error::Invalid("the candidate: a face references a missing vertex".into()));
    }
    let truth = design.unwrap_or(reference);
    let (lo, hi) = used_bbox(truth);
    let d = dist(lo, hi);
    let status = candidate_status(candidate);
    let mut out = BenchScore {
        status,
        truth: if design.is_some() { "design" } else { "input" },
        d,
        candidate_faces: candidate.n_faces(),
        candidate_vertices: candidate.n_verts(),
        metrics: BenchMetrics::nan(),
        truth_to_candidate: Direction::nan(),
        candidate_to_truth: Direction::nan(),
        bake: BakeCounts::default(),
        views: Vec::new(),
    };
    if status != CandidateStatus::Ok {
        return Ok(out);
    }
    let n = p.samples;
    let thr = p.vis_threshold;
    let cage = p.cage_rel * d;
    let (s_truth, s_cand, s_input) = (mix64(p.seed ^ 1), mix64(p.seed ^ 2), mix64(p.seed ^ 3));
    let w_t = face_visibility(truth, &p.vis)?.score;
    let wt = |f: u32| -> f64 { w_t.get(f as usize).map_or(0.0, |x| *x as f64) };
    // per vertex of the truth: the largest w of its faces (vertex probes of the truth -> candidate direction)
    let mut wv_t = vec![0.0f64; truth.n_verts()];
    for (f, t) in truth.triangles.iter().enumerate() {
        for &v in t {
            wv_t[v as usize] = wv_t[v as usize].max(w_t[f] as f64);
        }
    }
    let (tt, tc) = (Target::new(truth), Target::new(candidate));
    let (cdf_t, cdf_c) = (AreaCdf::new(truth), AreaCdf::new(candidate));

    // truth -> candidate: a truth sample carries its own face's w. Its coverage c = min(1, w(g') / (COVERAGE_BAND w)),
    // g' = the truth face closest to the sample's nearest candidate point: how far the candidate -> truth direction
    // sees the candidate surface there (0 when it is nearer a hidden truth sheet; see `mean_vis_two_sided`).
    // Also records the truth face `f` (for `component_coverage`) and whether the closest candidate face's normal
    // faces > 90 deg away from the truth face's normal (for `back_facing_vis_share`).
    let t2c_cov: Vec<(Probe, f64, u32, bool)> = (0..n as u64)
        .into_par_iter()
        .map(|i| match cdf_t.sample(truth, s_truth, i) {
            Some((p, f, _)) => {
                let (dd, g, q) = tc.closest_point(p);
                let w = wt(f);
                let c = if w > 0.0 { (wt(tt.closest(q).1) / (COVERAGE_BAND * w)).min(1.0) } else { 0.0 };
                let back = g != u32::MAX && dot(tt.normals[f as usize], tc.normals[g as usize]) < 0.0;
                ((dd, w, g), c, f, back)
            }
            None => ((f64::NAN, 0.0, u32::MAX), 0.0, u32::MAX, false),
        })
        .collect();
    let t2c: Vec<Probe> = t2c_cov.iter().map(|x| x.0).collect();
    let n_vis_a = t2c_cov.iter().filter(|x| x.0 .1 > 0.0).count();
    let cov_weight_sum: f64 = t2c_cov.iter().map(|x| x.0 .1 * x.1).sum();
    let cov_mean_vis = weighted_mean(&t2c_cov.iter().map(|x| (x.0 .0 / d, x.0 .1 * x.1)).collect::<Vec<_>>());
    let full_a = t2c_cov.iter().all(|x| x.0 .1 == 0.0 || x.1 == 1.0);
    let back_facing_vis_share = {
        let (mut s, mut ws) = (0.0f64, 0.0f64);
        for &((_, w, _), _, _, back) in &t2c_cov {
            if w > 0.0 {
                if back {
                    s += w;
                }
                ws += w;
            }
        }
        if ws > 0.0 { s / ws } else { f64::NAN }
    };
    let component_coverage = {
        let et_t = crate::edges::EdgeTable::build(&truth.triangles);
        let (comp_lab, comp_sizes) = crate::edges::face_components(&truth.triangles, &et_t, |f| {
            let t = truth.triangles[f];
            t[0] != t[1] && t[1] != t[2] && t[0] != t[2]
        });
        let nc = comp_sizes.len();
        let mut comp_vis_area = vec![0.0f64; nc];
        let mut comp_best_face: Vec<(f64, u32)> = vec![(0.0, u32::MAX); nc];
        for (f, &c) in comp_lab.iter().enumerate() {
            if c != u32::MAX {
                let va = truth.face_area(f) * wt(f as u32);
                if va > 0.0 {
                    let ci = c as usize;
                    comp_vis_area[ci] += va;
                    if va > comp_best_face[ci].0 {
                        comp_best_face[ci] = (va, f as u32);
                    }
                }
            }
        }
        let mut comp_w_tot = vec![0.0f64; nc];
        let mut comp_w_in = vec![0.0f64; nc];
        for &((dd, w, _), _, f, _) in &t2c_cov {
            if w > 0.0 && f != u32::MAX {
                let c = comp_lab[f as usize];
                if c != u32::MAX {
                    let ci = c as usize;
                    comp_w_tot[ci] += w;
                    if dd <= cage {
                        comp_w_in[ci] += w;
                    }
                }
            }
        }
        // A visible component counts as covered when at least half of its visible sample weight lies within `cage`
        // (0.02 d) of the candidate (avoiding a single touching seam/corner giving credit to a deleted component).
        // Any visible component that received 0 area samples falls back to its largest visible face's centroid.
        let (mut cov_area, mut tot_area) = (0.0f64, 0.0f64);
        for ci in 0..nc {
            let va = comp_vis_area[ci];
            if va > 0.0 {
                tot_area += va;
                let covered = if comp_w_tot[ci] > 0.0 {
                    comp_w_in[ci] >= 0.5 * comp_w_tot[ci]
                } else {
                    let f = comp_best_face[ci].1;
                    if f != u32::MAX {
                        let (a, b, c) = truth.tri(f as usize);
                        let centroid = scale(add(add(a, b), c), 1.0 / 3.0);
                        tc.closest(centroid).0 <= cage
                    } else {
                        false
                    }
                };
                if covered {
                    cov_area += va;
                }
            }
        }
        if tot_area > 0.0 { cov_area / tot_area } else { f64::NAN }
    };
    drop(t2c_cov);
    let t2c_v = probe_vertices(truth, n, &tc, &|v, _| wv_t[v as usize]);
    out.truth_to_candidate = direction(&t2c, &t2c_v, d, thr);

    // candidate -> truth: a candidate sample carries the w of its closest truth face; normal deviation and the bake
    // proxy per candidate sample
    let cn = corner_normals(candidate, p.smooth_split_deg);
    let cos_wrong = p.wrong_sheet_deg.to_radians().cos();
    // (distance, w, normal deviation deg, bake: 0 miss / 1 wrong / 2 ok, bake angle deg)
    let c2r: Vec<(f64, f64, f64, u8, f64)> = (0..n as u64)
        .into_par_iter()
        .map(|i| {
            let (q, f, bc) = cdf_c.sample(candidate, s_cand, i).expect("the candidate has area");
            let (dd, g) = tt.closest(q);
            let (nf, ng) = (tc.normals[f as usize], tt.normals[g as usize]);
            let cnr = cn[f as usize];
            let mut sn = normalize(add(add(scale(cnr[0], bc[0]), scale(cnr[1], bc[1])), scale(cnr[2], bc[2])));
            if norm2(sn) == 0.0 {
                sn = nf;
            }
            let o = add(q, scale(sn, cage));
            let (kind, ang) = match tt.bvh.first_hit(o, scale(sn, -1.0), 0.0, 2.0 * cage) {
                None => (0u8, f64::NAN),
                Some(h) => {
                    let nh = tt.normals[tt.ids[h.prim as usize] as usize];
                    if dot(nh, ng) < cos_wrong {
                        (1, f64::NAN)
                    } else {
                        (2, angle_deg(nh, ng))
                    }
                }
            };
            (dd, wt(g), angle_deg(nf, ng), kind, ang)
        })
        .collect();
    let c2t: Vec<Probe> = c2r.iter().map(|x| (x.0, x.1, 0)).collect();
    let c2t_v = probe_vertices(candidate, n, &tt, &|_, g| wt(g));
    out.candidate_to_truth = direction(&c2t, &c2t_v, d, thr);
    let bar_wa = if n_vis_a > 0 { out.truth_to_candidate.weight_sum / n_vis_a as f64 } else { 0.0 };
    let cb_of = |wc: f64| -> f64 {
        if bar_wa > 0.0 {
            (wc / (COVERAGE_BAND * bar_wa)).min(1.0)
        } else if wc > 0.0 {
            1.0
        } else {
            0.0
        }
    };
    let cov = Coverage {
        weight_sum: cov_weight_sum,
        cand_share: c2r.iter().map(|x| cb_of(x.1)).sum::<f64>() / c2r.len() as f64,
        mean_vis: cov_mean_vis,
        full: full_a && c2r.iter().all(|x| cb_of(x.1) == 1.0),
    };
    let (a, b) = (&out.truth_to_candidate, &out.candidate_to_truth);
    let m = &mut out.metrics;
    m.mean_vis = mean_vis_two_sided(a, b, &cov);
    m.p99_vis = a.p99_vis.max(b.p99_vis);
    m.haus_vis = a.max_vis.max(b.max_vis);
    m.mean_all = 0.5 * (a.mean_all + b.mean_all);
    m.p99_all = a.p99_all.max(b.p99_all);
    m.haus_all = a.max_all.max(b.max_all);
    let nd: Vec<(f64, f64)> = c2r.iter().map(|x| (x.2, x.1)).collect();
    m.normal_dev_vis_deg = weighted_mean(&nd);
    m.normal_dev_vis_p95_deg = weighted_quantile(&nd, 0.95);
    m.back_facing_vis_share = back_facing_vis_share;
    let bk = &mut out.bake;
    bk.cage = cage;
    bk.rays = c2r.len();
    let mut err = 0.0f64;
    for x in &c2r {
        match x.3 {
            0 => bk.miss += 1,
            1 => bk.wrong += 1,
            _ => {
                bk.ok += 1;
                err += x.4;
            }
        }
    }
    m.bake_miss_share = bk.miss as f64 / bk.rays as f64;
    m.bake_wrong_share = bk.wrong as f64 / bk.rays as f64;
    m.bake_normal_err_deg = if bk.ok > 0 { err / bk.ok as f64 } else { f64::NAN };

    // deviation from the input
    if design.is_some() {
        let w_i = face_visibility(reference, &p.vis)?.score;
        let mut wv_i = vec![0.0f64; reference.n_verts()];
        for (f, t) in reference.triangles.iter().enumerate() {
            for &v in t {
                wv_i[v as usize] = wv_i[v as usize].max(w_i[f] as f64);
            }
        }
        let ti = Target::new(reference);
        let out_s = probe_samples(candidate, &cdf_c, s_cand, n, &ti, &|_, _| 1.0);
        let out_v = probe_vertices(candidate, n, &ti, &|_, _| 1.0);
        let dout = direction(&out_s, &out_v, d, thr);
        let in_s = probe_samples(reference, &AreaCdf::new(reference), s_input, n, &tc, &|f, _| w_i[f as usize] as f64);
        let in_v = probe_vertices(reference, n, &tc, &|v, _| wv_i[v as usize]);
        let din = direction(&in_s, &in_v, d, thr);
        m.dev_out_p99 = dout.p99_all;
        m.dev_out_max = dout.max_all;
        m.dev_in_p99 = din.p99_thr;
        m.dev_in_max = din.max_vis;
    } else {
        m.dev_out_p99 = b.p99_all;
        m.dev_out_max = b.max_all;
        m.dev_in_p99 = a.p99_thr;
        m.dev_in_max = a.max_vis;
    }

    // silhouettes: the 32 unique directions of the reference visibility's 64 (antipodes give the same mask)
    let (dirs, _) = view_directions(&p.vis)?;
    let views: Vec<V3> = dirs[..dirs.len() / 2].to_vec();
    out.views = views
        .par_iter()
        .map(|&v| {
            let fr = sil_frame(lo, hi, v, p.sil_width, p.sil_margin);
            let (mr, mc) = (silhouette_mask(truth, &fr), silhouette_mask(candidate, &fr));
            ViewScore {
                dir: fr.dir,
                iou: mask_iou(&mr, &mc),
                contour_px: contour_chamfer(&mr, &mc, fr.width),
                reference_pixels: mr.iter().filter(|x| **x).count(),
                candidate_pixels: mc.iter().filter(|x| **x).count(),
            }
        })
        .collect();
    let m = &mut out.metrics;
    let nv = out.views.len() as f64;
    m.sil_iou_mean = out.views.iter().map(|v| v.iou).sum::<f64>() / nv;
    m.sil_iou_min = out.views.iter().map(|v| v.iou).fold(f64::INFINITY, f64::min);
    m.sil_contour_px_mean = out.views.iter().map(|v| v.contour_px).sum::<f64>() / nv;
    m.sil_contour_px_max = out.views.iter().map(|v| v.contour_px).fold(f64::NEG_INFINITY, f64::max);

    // the candidate's own topology, never-seen shares, slivers and scale-invariant area
    let vc = face_visibility(candidate, &p.vis)?;
    let hs = hidden_share(candidate, &vc, 0);
    m.hidden_tri_share = hs.hidden[0].count_share;
    m.hidden_area_share = hs.hidden[0].area_share;
    let (sliver_area_share, sliver_tri_share, cand_area) = sliver_shares(candidate, SLIVER_ANGLE_DEG);
    m.sliver_area_share = sliver_area_share;
    m.sliver_tri_share = sliver_tri_share;
    m.area_out = cand_area / (d * d);
    m.area_ratio = cand_area / cdf_t.total();
    m.component_coverage = component_coverage;
    let topo = crate::halfedge::topology_report(candidate);
    let pinch = candidate.clone().split_pinch_vertices();
    m.manifold = Some(topo.nonmanifold_edges == 0 && pinch == 0);
    m.watertight = Some(topo.closed_manifold);
    m.components_out = Some(topo.components);
    m.pinch_vertices = Some(pinch);
    m.boundary_edges = Some(topo.boundary_edges);
    Ok(out)
}

// =====================================================================================================================
// ROUTER_v02 5.4: two-sided excess-deviation guard (B4, B5).
// Units: fractions of `d` (the truth bounding-box diagonal), matching `BenchMetrics::{dev_out_*, dev_in_*}`.
// =====================================================================================================================

/// Multiplier on `delta_inj` in `g = max(DEV_GUARD_INJ_MULT * delta_inj, DEV_GUARD_MIN_G)` (ROUTER_v02 5.4).
pub const DEV_GUARD_INJ_MULT: f64 = 1.5;
/// Lower bound on `g` (fraction of `d`): `0.005 d` (ROUTER_v02 5.4).
pub const DEV_GUARD_MIN_G: f64 = 0.005;
/// Temporary limit on uncalibrated `generated-no-truth` items until L14 lands: `0.01 d` (ROUTER_v02 5.4).
pub const DEV_GUARD_UNCAL_G: f64 = 0.01;
/// P99 excess divisor: P99 excesses must stay `<= g / 3` (ROUTER_v02 5.4).
pub const DEV_GUARD_P99_DIV: f64 = 3.0;

/// Truth class for [`deviation_guard`] (ROUTER_v02 5.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum DeviationTruth {
    Input,
    Design,
    GeneratedNoTruth,
}

/// Guard verdict matching `scripts/bench/score.py` (`VALID_GUARDS`: `pass`, `fail`, `uncalibrated`;
/// `not_applicable` maps to `""` on `input` / `pro-lod` CSV rows).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviationGuardStatus {
    Pass,
    Fail,
    Uncalibrated,
    NotApplicable,
}

/// Result of [`deviation_guard`] (ROUTER_v02 5.4). All excesses and limits are fractions of `d`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DeviationGuard {
    pub truth: DeviationTruth,
    pub excess_out_p99: f64,
    pub excess_out_max: f64,
    pub excess_in_p99: f64,
    pub excess_in_max: f64,
    pub delta_inj: Option<f64>,
    pub degrader_calibrated: bool,
    pub g: Option<f64>,
    pub p99_limit: Option<f64>,
    pub guard: DeviationGuardStatus,
    /// True only when `guard == DeviationGuardStatus::Pass`.
    pub passed: bool,
    pub reasons: Vec<String>,
}

/// Evaluate the ROUTER_v02 5.4 two-sided excess-deviation guard of `arm` relative to the unregularised `unreg` arm
/// at the same budget.
///
/// `delta_inj` is in units of `d` (e.g. `max_displacement_bound.total_rel` from `scripts/bench/gen/degrade.py` on
/// synthetic `design` items, or the L14 calibrated P95 jitter / `d` on `generated-no-truth` items).
/// - On `design` with `delta_inj = Some(di)`: `g = max(1.5 * di, 0.005)`, P99 excesses `<= g / 3`.
/// - On `generated-no-truth` with `degrader_calibrated = true` and `delta_inj = Some(di)`: same formula.
/// - On `generated-no-truth` with `degrader_calibrated = false`: checks against `g = 0.01 d` (P99 `<= g / 3`);
///   rows exceeding that fail (`Fail`), rows within it stay `Uncalibrated` until L14 lands.
/// - When `delta_inj` is missing on `design` or calibrated `generated-no-truth`, no threshold is invented: non-finite
///   or negative `dev_*` still fail (`Fail`), otherwise `Uncalibrated`.
/// - On `input`, excesses are still reported with `guard = NotApplicable`.
pub fn deviation_guard(
    arm: &BenchMetrics,
    unreg: &BenchMetrics,
    truth: DeviationTruth,
    delta_inj: Option<f64>,
    degrader_calibrated: bool,
) -> crate::Result<DeviationGuard> {
    if let Some(di) = delta_inj {
        if !di.is_finite() || di < 0.0 {
            return Err(crate::Error::Invalid(format!(
                "deviation_guard: delta_inj must be a finite non-negative number (got {di})"
            )));
        }
    }
    let excess_out_p99 = arm.dev_out_p99 - unreg.dev_out_p99;
    let excess_out_max = arm.dev_out_max - unreg.dev_out_max;
    let excess_in_p99 = arm.dev_in_p99 - unreg.dev_in_p99;
    let excess_in_max = arm.dev_in_max - unreg.dev_in_max;

    if truth == DeviationTruth::Input {
        return Ok(DeviationGuard {
            truth,
            excess_out_p99,
            excess_out_max,
            excess_in_p99,
            excess_in_max,
            delta_inj,
            degrader_calibrated,
            g: None,
            p99_limit: None,
            guard: DeviationGuardStatus::NotApplicable,
            passed: false,
            reasons: Vec::new(),
        });
    }

    let (g, p99_limit, force_uncalibrated) = match truth {
        DeviationTruth::Design => match delta_inj {
            Some(di) => {
                let gv = (DEV_GUARD_INJ_MULT * di).max(DEV_GUARD_MIN_G);
                (Some(gv), Some(gv / DEV_GUARD_P99_DIV), false)
            }
            None => (None, None, true),
        },
        DeviationTruth::GeneratedNoTruth => {
            if !degrader_calibrated {
                (Some(DEV_GUARD_UNCAL_G), Some(DEV_GUARD_UNCAL_G / DEV_GUARD_P99_DIV), true)
            } else if let Some(di) = delta_inj {
                let gv = (DEV_GUARD_INJ_MULT * di).max(DEV_GUARD_MIN_G);
                (Some(gv), Some(gv / DEV_GUARD_P99_DIV), false)
            } else {
                (None, None, true)
            }
        }
        DeviationTruth::Input => unreachable!(),
    };

    let mut reasons = Vec::new();
    let mut bad_metric = false;
    for (name, a, u, ex) in [
        ("dev_out_max", arm.dev_out_max, unreg.dev_out_max, excess_out_max),
        ("dev_in_max", arm.dev_in_max, unreg.dev_in_max, excess_in_max),
        ("dev_out_p99", arm.dev_out_p99, unreg.dev_out_p99, excess_out_p99),
        ("dev_in_p99", arm.dev_in_p99, unreg.dev_in_p99, excess_in_p99),
    ] {
        if !a.is_finite() || a < 0.0 {
            reasons.push(format!("{name} missing, non-finite, or negative on candidate"));
            bad_metric = true;
        }
        if !u.is_finite() || u < 0.0 {
            reasons.push(format!("{name} missing, non-finite, or negative on unreg"));
            bad_metric = true;
        }
        if a.is_finite() && a >= 0.0 && u.is_finite() && u >= 0.0 && !ex.is_finite() {
            reasons.push(format!("{name} excess is not finite"));
            bad_metric = true;
        }
    }

    let guard = if bad_metric {
        DeviationGuardStatus::Fail
    } else if let (Some(gv), Some(p99_lim)) = (g, p99_limit) {
        for (name, val, lim) in [
            ("excess_out_max", excess_out_max, gv),
            ("excess_in_max", excess_in_max, gv),
            ("excess_out_p99", excess_out_p99, p99_lim),
            ("excess_in_p99", excess_in_p99, p99_lim),
        ] {
            if val > lim {
                reasons.push(format!("{name} {val:.6} > {lim:.6}"));
            }
        }
        if !reasons.is_empty() {
            DeviationGuardStatus::Fail
        } else if force_uncalibrated {
            reasons.push(format!(
                "degrader_calibrated is false on generated-no-truth (within uncalibrated g = {DEV_GUARD_UNCAL_G} d)"
            ));
            DeviationGuardStatus::Uncalibrated
        } else {
            DeviationGuardStatus::Pass
        }
    } else {
        let what = match truth {
            DeviationTruth::Design => "design",
            DeviationTruth::GeneratedNoTruth => "generated-no-truth",
            DeviationTruth::Input => unreachable!(),
        };
        reasons.push(format!("missing delta_inj for {what} deviation guard"));
        DeviationGuardStatus::Uncalibrated
    };

    Ok(DeviationGuard {
        truth,
        excess_out_p99,
        excess_out_max,
        excess_in_p99,
        excess_in_max,
        delta_inj,
        degrader_calibrated,
        g,
        p99_limit,
        passed: guard == DeviationGuardStatus::Pass,
        guard,
        reasons,
    })
}

#[cfg(test)]
mod polish9_tests {
    use super::*;

    /// A face whose three corners coincide has no angle: `quality` must count it as below 30 deg (min angle 0), not
    /// read it as a 90 deg corner.
    #[test]
    fn quality_counts_fully_collapsed_face_as_degenerate() {
        let h = 0.75f64.sqrt();
        let m = TriMesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, h, 0.0], [5.0, 5.0, 5.0], [5.0, 5.0, 5.0], [5.0, 5.0, 5.0]],
            vec![[0, 1, 2], [3, 4, 5]],
        );
        let q = quality(&m);
        assert_eq!(q.min_angle_deg, 0.0);
        assert_eq!(q.frac_angle_below_30, 0.5);
    }
}
