//! S4 cross-field (M2): a smooth 4-RoSy direction field on the triangles, solved as one sparse linear system.
//!
//! Methods (docs/PAPERS.md; implemented from the papers, no code read or copied):
//! - Representation: one complex number z_f per face in the face's own frame (e1 = the first edge, e2 = n x e1);
//!   the cross direction is arg(z_f) / 4 (Ray, Vallet, Li, Levy 2008, "N-Symmetry Direction Field Design", the
//!   power-vector / complex representation of an N-RoSy field, PAPERS #11).
//! - Smoothness: the face-based discrete connection energy of Knoppel, Crane, Pinkall, Schroder 2013, "Globally
//!   Optimal Direction Fields" (PAPERS #10), §4-§5: across an interior edge shared by faces f and g, with t_f, t_g the
//!   angles of the shared edge vector in each frame (the Levi-Civita transport across an edge keeps the angle to the
//!   edge), the term is w_e |z_f - r_e z_g|^2 with r_e = exp(4i (t_f - t_g)). The weight w_e = 3 l_e^2 / (2 (A_f + A_g))
//!   is the primal edge length over the centroid-to-centroid distance across it (the dual-edge ratio).
//! - Constraints and alignment (Knoppel 2013 §6 "alignment" with a mass-weighted target; the hard / Dirichlet form
//!   as in Bommes, Zimmer, Kobbelt 2009 PAPERS #8 §4, faces next to a feature fixed to it):
//!   hard: faces next to a feature edge get z = exp(4i theta) of the feature's direction (a chord along the feature
//!   chain, `tangent_hops` edges each way, so a voxel zig-zag does not twist the field);
//!   soft: alpha_f |z_f - q_f|^2 with q_f from principal curvature directions (Rusinkiewicz 2004, "Estimating
//!   Curvatures and Their Derivatives on Triangle Meshes", per-face second fundamental form from vertex-normal
//!   differences, PAPERS #13) weighted by anisotropy, and from guide `flow` strokes / loops (docs/DESIGN.md §2).
//! - Prescribed poles: the 1-ring of the pole's vertex is fixed to a pattern whose index is (4 - valence) / 4
//!   (the cross turns by an equal share of 2 pi k - K across each spoke, K the angle defect), rotated to the best fit
//!   of a first solve without poles. (A local stand-in for trivial connections, Crane, Desbrun, Schroder 2010.)
//! - Solve: K x = b, K symmetric positive definite (real 2x2 blocks of the Hermitian form), sparse Cholesky (`faer`,
//!   AMD ordering). Components with no constraint at all get the smoothest field: the smallest eigenvector of
//!   (A, M) by inverse iteration with the same factorisation (Knoppel 2013 §5.1).
//! - Singularities: per vertex fan, index = (sum of the cross's turns across the spokes, each wrapped to
//!   (-pi/4, pi/4], + the angle defect) / 2 pi, a multiple of 1/4 (Ray et al. 2008 §3; Poincare-Hopf: the sum is chi).

use crate::edges::EdgeTable;
use crate::features::FeatureSet;
use crate::math::*;
use crate::mesh::TriMesh;
use serde::{Deserialize, Serialize};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, TAU};

/// Parameters of the cross-field solve. Every weight is dimensionless: soft terms are scaled by A_f / total area, so
/// their sum is O(1) like the Dirichlet energy and the screening length does not shrink with resolution (rework-1:
/// the M2 build used A_f / mean area, an O(N) weight; V-FYMESHER-M2 bug (i)).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FieldParams {
    /// Faces next to a feature edge are fixed to the feature's direction.
    pub hard_features: bool,
    /// The feature direction at an edge = chord over this many feature edges each way along its chain (0 = the edge).
    pub tangent_hops: usize,
    /// A face next to several feature edges is fixed only when |sum w exp(4i theta)| >= conflict_min * sum w
    /// (otherwise the directions disagree, e.g. a sliver at a 45 degree corner, and the face stays free).
    pub conflict_min: f64,
    /// Feature clusters: a junction (feature degree >= 3) with another junction within `cluster_hops` feature edges is
    /// "dense"; feature edges touching a dense junction are a cluster (a band of sharp edges, e.g. the barrel's rolled
    /// chime, where every edge of a 2-3 mm tube is > 35 deg): their faces are not fixed to edge directions (which
    /// point every way there) but aligned softly with weight `w_cluster` to the min-curvature direction (along the
    /// tube), times the face's curvature anisotropy (a flat cluster face has no trustworthy direction). 0 = off
    /// (every feature edge is a chain edge). Isolated junctions (a box corner) stay hard.
    pub cluster_hops: usize,
    pub w_cluster: f64,
    /// Weight of the principal-curvature alignment (0 = off).
    pub w_curv: f64,
    /// Area-weighted smoothing passes of the per-face curvature tensors (across interior edges).
    pub curv_smooth: usize,
    /// Anisotropy = |k1 - k2| / (|k1| + |k2| + kappa0), kappa0 = 1 / (curv_r0_rel x bbox diagonal).
    pub curv_r0_rel: f64,
    /// Weight of guide flow strokes and loops (times the stroke's own weight).
    pub w_stroke: f64,
    /// Strokes with weight >= this, and loops with keep = "exact", are hard constraints.
    pub stroke_hard_weight: f64,
    /// Honour guide poles (prescribed singularities).
    pub poles: bool,
    /// Field proxy: Taubin lambda|mu smoothing passes (umbrella weights; Taubin 1995, "A Signal Processing Approach To
    /// Fair Surface Design") applied to a copy of the positions; frames, transport, constraints and singularities use the
    /// proxy, the directions are then projected back into the original faces. Voxel-sealed crevices (the barrel's chime:
    /// 1,204 vertices with |angle defect| > 60 deg on the 200k copy, 1,092 on the clean HIGH) are cone points that put a
    /// singularity on any field; the proxy spreads their curvature. 0 = off.
    pub proxy_smooth: usize,
    /// Inverse-iteration steps for components without any constraint.
    pub eig_iters: usize,
    /// Regularisation eps * M added to K (also the inverse-iteration shift).
    pub eps: f64,
}

impl Default for FieldParams {
    fn default() -> Self {
        FieldParams {
            hard_features: true,
            tangent_hops: 2,
            conflict_min: 0.5,
            cluster_hops: 2,
            w_cluster: 10.0,
            w_curv: 0.1,
            curv_smooth: 4,
            curv_r0_rel: 1.0,
            w_stroke: 1.0,
            stroke_hard_weight: 10.0,
            poles: true,
            proxy_smooth: 0,
            eig_iters: 60,
            eps: 1e-8,
        }
    }
}

/// Per-face frames and the dual edges (interior, consistently oriented edges).
#[derive(Clone, Debug, Default)]
pub struct Frames {
    pub e1: Vec<V3>,
    pub e2: Vec<V3>,
    pub n: Vec<V3>,
    pub area: Vec<f64>,
    pub mean_area: f64,
    pub total_area: f64,
    /// (f, g, t_f, t_g, w): the shared edge vector's angle in f's and g's frame, and the weight.
    pub dual: Vec<(u32, u32, f64, f64, f64)>,
    /// Interior edges skipped because the two faces run the edge the same way (inconsistent orientation).
    pub skipped_inconsistent: usize,
    /// rework-2 (V-FYMESHER-M2.2 MUST (M1)): faces with (near-)zero area or a zero first edge (`degenerate_face`):
    /// their frame is all zero, they carry no dual edge, and their mass is floored (`MASS_FLOOR`), so the Cholesky
    /// never sees a zero pivot and no NaN enters the field. The JAX build (`field_m2.geometry`) uses the same rule.
    pub degenerate: Vec<bool>,
    /// Interior edges skipped because a face on either side is degenerate.
    pub skipped_degenerate: usize,
}

/// A face is degenerate when its area is at most this fraction of the mean face area (or its first edge is 0).
pub const DEGENERATE_AREA_REL: f64 = 1e-12;
/// Floor of the per-face mass A_f / mean area in the eps term (rework-2, MUST (M1)).
pub const MASS_FLOOR: f64 = 1e-6;
/// Upper bound of the closest-point samples taken along one guide-stroke segment (normal strokes need ~length / mean
/// edge length, far below this).
pub const MAX_STROKE_SAMPLES_PER_SEGMENT: usize = 1 << 16;

pub fn frames(m: &TriMesh, et: &EdgeTable) -> Frames {
    let nf = m.n_faces();
    let mut fr = Frames { e1: Vec::with_capacity(nf), e2: Vec::with_capacity(nf), n: Vec::with_capacity(nf), area: Vec::with_capacity(nf), ..Default::default() };
    for f in 0..nf {
        let (a, b, c) = m.tri(f);
        fr.area.push(0.5 * norm(tri_normal_raw(a, b, c)));
    }
    fr.total_area = fr.area.iter().sum::<f64>();
    fr.mean_area = fr.total_area / nf.max(1) as f64;
    let amin = DEGENERATE_AREA_REL * fr.mean_area;
    for f in 0..nf {
        let (a, b, c) = m.tri(f);
        let nr = tri_normal_raw(a, b, c);
        let e = sub(b, a);
        let degen = fr.area[f].partial_cmp(&amin) != Some(std::cmp::Ordering::Greater) || norm(e) == 0.0;
        fr.degenerate.push(degen);
        if degen {
            fr.e1.push([0.0; 3]);
            fr.e2.push([0.0; 3]);
            fr.n.push([0.0; 3]);
            continue;
        }
        let n = normalize(nr);
        let e1 = normalize(e);
        fr.e2.push(cross(n, e1));
        fr.e1.push(e1);
        fr.n.push(n);
    }
    for e in 0..et.len() {
        let inc = et.incidences(e);
        if inc.len() != 2 {
            continue;
        }
        let (f, g) = ((inc[0] >> 2) as usize, (inc[1] >> 2) as usize);
        let (ci, cj) = ((inc[0] & 3) as usize, (inc[1] & 3) as usize);
        let tf = m.triangles[f];
        let tg = m.triangles[g];
        let (a, b) = (tf[ci], tf[(ci + 1) % 3]);
        let (ga, gb) = (tg[cj], tg[(cj + 1) % 3]);
        if !(ga == b && gb == a) {
            fr.skipped_inconsistent += 1;
            continue;
        }
        if fr.degenerate[f] || fr.degenerate[g] {
            fr.skipped_degenerate += 1;
            continue;
        }
        let d = sub(m.positions[b as usize], m.positions[a as usize]);
        let t_f = dot(d, fr.e2[f]).atan2(dot(d, fr.e1[f]));
        let t_g = dot(d, fr.e2[g]).atan2(dot(d, fr.e1[g]));
        let l2 = norm2(d);
        let w = 3.0 * l2 / (2.0 * (fr.area[f] + fr.area[g])).max(1e-300);
        fr.dual.push((f as u32, g as u32, t_f, t_g, w));
    }
    fr
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct C {
    pub re: f64,
    pub im: f64,
}
impl C {
    pub fn cis(a: f64) -> C {
        C { re: a.cos(), im: a.sin() }
    }
    fn add(self, o: C) -> C {
        C { re: self.re + o.re, im: self.im + o.im }
    }
    fn scale(self, s: f64) -> C {
        C { re: self.re * s, im: self.im * s }
    }
    fn abs(self) -> f64 {
        // Hard constraints are normalised by this length. Some libm builds use an
        // FMA hypot and some do not; one ulp here moves vertices after relaxation.
        // Borges, "An Improved Algorithm for hypot(a,b)": correct the rounded
        // root by (r² - x² - y²)/(2r), grouping around an exact subtraction.
        let (x, y) = (self.re.abs(), self.im.abs());
        let (x, y) = if x < y { (y, x) } else { (x, y) };
        if y <= x * (f64::EPSILON / 4.0) {
            return x + y;
        }
        // Keep the correction products normal even for extreme input scales.
        let scale = if x > 2.0_f64.powi(511) {
            2.0_f64.powi(-600)
        } else if y < 2.0_f64.powi(-459) {
            2.0_f64.powi(600)
        } else {
            1.0
        };
        let (x, y) = (x * scale, y * scale);
        let r = (x * x + y * y).sqrt();
        let residual = if r <= 2.0 * y {
            let d = r - y;
            x * (2.0 * d - x) + d * (d - 2.0 * (x - y))
        } else {
            let d = r - x;
            2.0 * d * (x - 2.0 * y) + (y * (4.0 * d - y) + d * d)
        };
        (r - residual / (2.0 * r)) / scale
    }
    fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }
}

/// The constraint set handed to the solver (also exported to the JAX cross-check).
#[derive(Clone, Debug, Default)]
pub struct Constraints {
    pub hard: Vec<Option<C>>,
    /// (alpha, target) per face; alpha = 0 means none.
    pub soft: Vec<(f64, C)>,
    pub hard_feature_faces: usize,
    pub conflict_faces: usize,
    pub soft_curv_faces: usize,
    pub stroke_faces: usize,
    pub cluster_faces: usize,
    pub cluster_edges: usize,
}

/// Feature direction per feature edge (sorted vertex pair -> unit vector), the chord over `hops` edges each way along
/// the chain (stops at corners, line ends and junctions).
pub fn feature_tangents(m: &TriMesh, fs: &FeatureSet, hops: usize) -> std::collections::HashMap<(u32, u32), V3> {
    let mut nb: Vec<Vec<u32>> = vec![Vec::new(); m.n_verts()];
    for &(a, b) in &fs.edges {
        nb[a as usize].push(b);
        nb[b as usize].push(a);
    }
    let walk = |from: u32, start: u32| -> u32 {
        // walk away from `from` through `start`
        let (mut prev, mut cur) = (from, start);
        for _ in 0..hops {
            if nb[cur as usize].len() != 2 {
                break;
            }
            let nx = if nb[cur as usize][0] == prev { nb[cur as usize][1] } else { nb[cur as usize][0] };
            prev = cur;
            cur = nx;
        }
        cur
    };
    let mut out = std::collections::HashMap::with_capacity(fs.edges.len());
    for &(a, b) in &fs.edges {
        let (pa, pb) = (walk(b, a), walk(a, b));
        let mut t = normalize(sub(m.positions[pb as usize], m.positions[pa as usize]));
        if norm(t) == 0.0 {
            t = normalize(sub(m.positions[b as usize], m.positions[a as usize]));
        }
        out.insert((a, b), t);
    }
    out
}

fn angle_in(fr: &Frames, f: usize, d: V3) -> f64 {
    dot(d, fr.e2[f]).atan2(dot(d, fr.e1[f]))
}

/// Per-face principal curvature (Rusinkiewicz 2004 §3, per-face second fundamental form by least squares over the
/// three edges' vertex-normal differences), smoothed as 3D tensors. Returns (direction angle of the first principal
/// direction in the face frame, anisotropy in [0, 1)).
pub fn curvature_directions(m: &TriMesh, fr: &Frames, smooth: usize, kappa0: f64) -> Vec<(f64, f64)> {
    let vn = m.vertex_normals();
    let nf = m.n_faces();
    let mut s3: Vec<[f64; 9]> = Vec::with_capacity(nf);
    for f in 0..nf {
        let t = m.triangles[f];
        let (u, v) = (fr.e1[f], fr.e2[f]);
        // normal equations of the 6 x 3 system [eu ev 0; 0 eu ev] (a b c)^T = [dn.u; dn.v]
        let mut ata = [[0.0; 3]; 3];
        let mut atb = [0.0; 3];
        for k in 0..3 {
            let (i, j) = (t[(k + 1) % 3] as usize, t[(k + 2) % 3] as usize);
            let e = sub(m.positions[j], m.positions[i]);
            let dn = sub(vn[j], vn[i]);
            let (eu, ev) = (dot(e, u), dot(e, v));
            let rows = [([eu, ev, 0.0], dot(dn, u)), ([0.0, eu, ev], dot(dn, v))];
            for (r, rhs) in rows {
                for p in 0..3 {
                    for q in 0..3 {
                        ata[p][q] += r[p] * r[q];
                    }
                    atb[p] += r[p] * rhs;
                }
            }
        }
        let x = solve3(ata, atb).unwrap_or([0.0; 3]);
        let (a, b, c) = (x[0], x[1], x[2]);
        let mut s = [0.0; 9];
        for p in 0..3 {
            for q in 0..3 {
                s[3 * p + q] = a * u[p] * u[q] + b * (u[p] * v[q] + v[p] * u[q]) + c * v[p] * v[q];
            }
        }
        s3.push(s);
    }
    for _ in 0..smooth {
        let mut acc: Vec<[f64; 9]> = (0..nf).map(|f| s3[f].map(|x| x * fr.area[f])).collect();
        let mut wsum: Vec<f64> = fr.area.clone();
        for &(f, g, _, _, _) in &fr.dual {
            let (f, g) = (f as usize, g as usize);
            for k in 0..9 {
                acc[f][k] += s3[g][k] * fr.area[g];
                acc[g][k] += s3[f][k] * fr.area[f];
            }
            wsum[f] += fr.area[g];
            wsum[g] += fr.area[f];
        }
        for f in 0..nf {
            if wsum[f] > 0.0 {
                s3[f] = acc[f].map(|x| x / wsum[f]);
            }
        }
    }
    (0..nf)
        .map(|f| {
            let (u, v) = (fr.e1[f], fr.e2[f]);
            let s = &s3[f];
            let q = |x: V3, y: V3| -> f64 {
                let mut r = 0.0;
                for p in 0..3 {
                    for k in 0..3 {
                        r += x[p] * s[3 * p + k] * y[k];
                    }
                }
                r
            };
            let (a, b, c) = (q(u, u), 0.5 * (q(u, v) + q(v, u)), q(v, v));
            let phi = 0.5 * (2.0 * b).atan2(a - c);
            let mean = 0.5 * (a + c);
            let rad = (0.25 * (a - c) * (a - c) + b * b).sqrt();
            let (k1, k2) = (mean + rad, mean - rad);
            (phi, (k1 - k2).abs() / (k1.abs() + k2.abs() + kappa0))
        })
        .collect()
}

fn solve3(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    let scale = a.iter().flatten().map(|x| x.abs()).fold(0.0, f64::max);
    if det.abs() <= 1e-14 * scale * scale * scale || scale == 0.0 {
        return None;
    }
    let mut x = [0.0; 3];
    for (i, xi) in x.iter_mut().enumerate() {
        let mut m = a;
        for r in 0..3 {
            m[r][i] = b[r];
        }
        let d = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        *xi = d / det;
    }
    Some(x)
}

/// Split a feature set into chain edges and cluster edges (see `FieldParams::cluster_hops`).
pub fn split_clusters(m: &TriMesh, fs: &FeatureSet, hops: usize) -> (FeatureSet, std::collections::HashSet<(u32, u32)>) {
    let mut cl = std::collections::HashSet::new();
    if hops == 0 {
        return (fs.clone(), cl);
    }
    let mut nb: Vec<Vec<u32>> = vec![Vec::new(); m.n_verts()];
    for &(a, b) in &fs.edges {
        nb[a as usize].push(b);
        nb[b as usize].push(a);
    }
    let junction = |v: u32| nb[v as usize].len() >= 3;
    let mut dense = vec![false; m.n_verts()];
    for v in 0..m.n_verts() as u32 {
        if !junction(v) {
            continue;
        }
        // BFS up to `hops` along feature edges
        let mut frontier = vec![v];
        let mut seen = std::collections::HashSet::from([v]);
        'h: for _ in 0..hops {
            let mut nx = Vec::new();
            for &u in &frontier {
                for &w in &nb[u as usize] {
                    if seen.insert(w) {
                        if junction(w) {
                            dense[v as usize] = true;
                            break 'h;
                        }
                        nx.push(w);
                    }
                }
            }
            frontier = nx;
        }
    }
    let mut chain = FeatureSet::default();
    for &(a, b) in &fs.edges {
        if dense[a as usize] || dense[b as usize] {
            cl.insert((a, b));
        } else {
            chain.edges.insert((a, b));
        }
    }
    chain.classify_with_turn(&m.positions, 35.0);
    (chain, cl)
}

/// Feature (hard), curvature and stroke (soft) constraints.
pub fn build_constraints(m: &TriMesh, et: &EdgeTable, fr: &Frames, fs: &FeatureSet, guides: Option<&crate::Guides>, p: &FieldParams) -> Constraints {
    let nf = m.n_faces();
    let mut c = Constraints { hard: vec![None; nf], soft: vec![(0.0, C { re: 0.0, im: 0.0 }); nf], ..Default::default() };
    let (chain, cluster) = split_clusters(m, fs, if p.w_cluster > 0.0 { p.cluster_hops } else { 0 });
    let need_curv = p.w_curv > 0.0 || !cluster.is_empty();
    let cd = if need_curv {
        let kappa0 = 1.0 / (p.curv_r0_rel * m.bbox_diag()).max(1e-300);
        curvature_directions(m, fr, p.curv_smooth, kappa0)
    } else {
        Vec::new()
    };
    if p.w_curv > 0.0 {
        for f in 0..nf {
            let (phi, an) = cd[f];
            let alpha = p.w_curv * fr.area[f] / fr.total_area.max(1e-300) * an;
            if alpha > 0.0 {
                c.soft[f] = (alpha, C::cis(4.0 * phi));
                c.soft_curv_faces += 1;
            }
        }
    }
    if p.hard_features && !fs.edges.is_empty() {
        let tang = feature_tangents(m, &chain, p.tangent_hops);
        let mut acc: Vec<(C, f64)> = vec![(C { re: 0.0, im: 0.0 }, 0.0); nf];
        let mut in_cluster = vec![false; nf];
        for e in 0..et.len() {
            let (a, b) = crate::edges::unkey(et.keys[e]);
            if cluster.contains(&(a, b)) {
                for &i in et.incidences(e) {
                    in_cluster[(i >> 2) as usize] = true;
                }
                continue;
            }
            let Some(&t) = tang.get(&(a, b)) else { continue };
            let w = dist(m.positions[a as usize], m.positions[b as usize]);
            for &i in et.incidences(e) {
                let f = (i >> 2) as usize;
                let th = angle_in(fr, f, t);
                acc[f].0 = acc[f].0.add(C::cis(4.0 * th).scale(w));
                acc[f].1 += w;
            }
        }
        for f in 0..nf {
            let (s, w) = acc[f];
            if w > 0.0 {
                if s.abs() >= p.conflict_min * w {
                    c.hard[f] = Some(s.scale(1.0 / s.abs()));
                    c.hard_feature_faces += 1;
                    continue;
                } else {
                    c.conflict_faces += 1;
                }
            }
            if in_cluster[f] {
                let alpha = p.w_cluster * fr.area[f] / fr.total_area.max(1e-300) * cd[f].1;
                if alpha > 0.0 {
                    c.soft[f] = (alpha, C::cis(4.0 * cd[f].0));
                }
                c.cluster_faces += 1;
            }
        }
        c.cluster_edges = cluster.len();
    }
    if let Some(g) = guides {
        // flow strokes + loops: soft alignment (hard when weight >= stroke_hard_weight / keep = exact)
        let mut lines: Vec<(Vec<V3>, bool, f64, bool)> = Vec::new();
        for s in &g.strokes {
            if s.kind == crate::guides::StrokeKind::Flow {
                lines.push((s.points.clone(), s.closed, s.weight, s.weight >= p.stroke_hard_weight));
            }
        }
        for l in &g.loops {
            lines.push((l.points.clone(), true, 1.0, l.keep == "exact"));
        }
        if !lines.is_empty() && nf > 0 {
            let bvh = crate::bvh::Bvh::from_mesh(m);
            let h = m.mean_edge_length().max(1e-12);
            let mut acc: Vec<(C, f64, bool)> = vec![(C { re: 0.0, im: 0.0 }, 0.0, false); nf];
            for (pts, closed, w, hard) in &lines {
                let mut pts = pts.clone();
                if *closed && pts.len() > 1 {
                    pts.push(pts[0]);
                }
                for s in pts.windows(2) {
                    let (a, b) = (s[0], s[1]);
                    let d = normalize(sub(b, a));
                    // bounded: a validated stroke point may be as far as f32::MAX, i.e. ~1e50 samples (a hang)
                    let n = ((dist(a, b) / h).ceil().max(1.0) as usize).min(MAX_STROKE_SAMPLES_PER_SEGMENT);
                    for k in 0..n {
                        let q = lerp(a, b, (k as f64 + 0.5) / n as f64);
                        let Some(hit) = bvh.closest(q) else { continue };
                        let f = hit.prim as usize;
                        let th = angle_in(fr, f, d);
                        acc[f].0 = acc[f].0.add(C::cis(4.0 * th).scale(*w));
                        acc[f].1 += *w;
                        acc[f].2 |= *hard;
                    }
                }
            }
            for f in 0..nf {
                let (s, w, hard) = acc[f];
                if w <= 0.0 || s.abs() < 1e-12 {
                    continue;
                }
                c.stroke_faces += 1;
                let q = s.scale(1.0 / s.abs());
                if hard {
                    if c.hard[f].is_none() {
                        c.hard[f] = Some(q);
                    }
                } else if c.hard[f].is_none() {
                    // strokes override curvature on their faces
                    c.soft[f] = (p.w_stroke * w, q);
                }
            }
        }
    }
    c
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct SolveStats {
    pub faces: usize,
    pub free_faces: usize,
    pub unknowns: usize,
    pub nnz: usize,
    pub unanchored_components: usize,
    pub eig_iterations: usize,
    pub seconds_assemble: f64,
    pub seconds_factor: f64,
    pub seconds_solve: f64,
}

/// Solve for z given frames and constraints. Returns z per face (hard faces = their target).
pub fn solve(fr: &Frames, c: &Constraints, p: &FieldParams) -> crate::Result<(Vec<C>, SolveStats)> {
    use faer::sparse::{SparseColMat, Triplet};
    let nf = fr.n.len();
    let t0 = std::time::Instant::now();
    let mut idx = vec![u32::MAX; nf];
    let mut nfree = 0usize;
    for f in 0..nf {
        if c.hard[f].is_none() {
            idx[f] = nfree as u32;
            nfree += 1;
        }
    }
    let mut st = SolveStats { faces: nf, free_faces: nfree, unknowns: 2 * nfree, ..Default::default() };
    let mut z: Vec<C> = (0..nf).map(|f| c.hard[f].unwrap_or(C { re: 0.0, im: 0.0 })).collect();
    if nfree == 0 {
        return Ok((z, st));
    }
    let n = 2 * nfree;
    let mut diag = vec![0.0f64; nfree];
    let mut b = vec![0.0f64; n];
    let mut off: Vec<(usize, usize, [f64; 4])> = Vec::new(); // (row block, col block, 2x2 row-major) for row < col
    let mut anchored = vec![false; nfree];
    let mut dsu = crate::edges::Dsu::new(nfree);
    let mass = |f: usize| (fr.area[f] / fr.mean_area.max(1e-300)).max(MASS_FLOOR);
    for f in 0..nf {
        if idx[f] != u32::MAX {
            let k = idx[f] as usize;
            diag[k] += p.eps * mass(f);
            let (al, q) = c.soft[f];
            if al > 0.0 {
                diag[k] += al;
                b[2 * k] += al * q.re;
                b[2 * k + 1] += al * q.im;
                anchored[k] = true;
            }
        }
    }
    for &(f, g, tf, tg, w) in &fr.dual {
        let (f, g) = (f as usize, g as usize);
        let r = C::cis(4.0 * (tf - tg));
        // R = [[c, -s], [s, c]] acts on z_g
        let (kf, kg) = (idx[f], idx[g]);
        match (kf != u32::MAX, kg != u32::MAX) {
            (true, true) => {
                let (kf, kg) = (kf as usize, kg as usize);
                diag[kf] += w;
                diag[kg] += w;
                // block (f, g) = -w R ; block (g, f) = -w R^T
                if kf < kg {
                    off.push((kf, kg, [-w * r.re, w * r.im, -w * r.im, -w * r.re]));
                } else {
                    off.push((kg, kf, [-w * r.re, -w * r.im, w * r.im, -w * r.re]));
                }
                dsu.union(kf as u32, kg as u32);
            }
            (true, false) => {
                let kf = kf as usize;
                let zg = z[g];
                diag[kf] += w;
                // b_f += w R z_g
                b[2 * kf] += w * (r.re * zg.re - r.im * zg.im);
                b[2 * kf + 1] += w * (r.im * zg.re + r.re * zg.im);
                anchored[kf] = true;
            }
            (false, true) => {
                let kg = kg as usize;
                let zf = z[f];
                diag[kg] += w;
                // b_g += w R^T z_f
                b[2 * kg] += w * (r.re * zf.re + r.im * zf.im);
                b[2 * kg + 1] += w * (-r.im * zf.re + r.re * zf.im);
                anchored[kg] = true;
            }
            (false, false) => {}
        }
    }
    // lower triangle only (Side::Lower): diagonal blocks (2 entries) + the transposed upper blocks
    let mut trip: Vec<Triplet<usize, usize, f64>> = Vec::with_capacity(2 * nfree + 4 * off.len());
    for (k, &d) in diag.iter().enumerate() {
        trip.push(Triplet::new(2 * k, 2 * k, d));
        trip.push(Triplet::new(2 * k + 1, 2 * k + 1, d));
    }
    // block (i, j) with i < j sits in the upper triangle; its transpose (j, i) in the lower one
    let mut merged: std::collections::BTreeMap<(usize, usize), f64> = std::collections::BTreeMap::new();
    for (i, j, m4) in off {
        // (row j, col i) block = m4^T
        let bt = [m4[0], m4[2], m4[1], m4[3]];
        for (r, cc, v) in [(0, 0, bt[0]), (0, 1, bt[1]), (1, 0, bt[2]), (1, 1, bt[3])] {
            *merged.entry((2 * j + r, 2 * i + cc)).or_default() += v;
        }
    }
    for ((r, cc), v) in merged {
        trip.push(Triplet::new(r, cc, v));
    }
    st.nnz = trip.len();
    let kmat = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &trip).map_err(|e| crate::Error::Invalid(format!("sparse build: {e:?}")))?;
    st.seconds_assemble = t0.elapsed().as_secs_f64();
    let t1 = std::time::Instant::now();
    // FYM-P1: the sparse factorisation reports no fraction (heartbeats; the watchdog covers a cancel inside it)
    crate::progress::stage("field.factor");
    let llt = crate::spd::Llt::new(kmat.as_ref()).map_err(|e| crate::Error::Invalid(format!("cholesky: {e}")))?;
    st.seconds_factor = t1.elapsed().as_secs_f64();
    let t2 = std::time::Instant::now();
    let mut rhs = faer::Mat::<f64>::zeros(n, 1);
    for i in 0..n {
        rhs[(i, 0)] = b[i];
    }
    let mut x = rhs;
    llt.solve_in_place(&mut x);
    // components with no anchor: smallest eigenvector by inverse iteration (per-component normalisation)
    let mut comp_anch: std::collections::HashMap<u32, bool> = std::collections::HashMap::new();
    let root: Vec<u32> = (0..nfree as u32).map(|k| dsu.find(k)).collect();
    for k in 0..nfree {
        *comp_anch.entry(root[k]).or_insert(false) |= anchored[k];
    }
    let mut xs: Vec<f64> = (0..n).map(|i| x[(i, 0)]).collect();
    let free_mass: Vec<f64> = {
        let mut v = vec![0.0; nfree];
        for f in 0..nf {
            if idx[f] != u32::MAX {
                v[idx[f] as usize] = mass(f);
            }
        }
        v
    };
    let unanch: Vec<usize> = (0..nfree).filter(|&k| !comp_anch[&root[k]]).collect();
    st.unanchored_components = comp_anch.values().filter(|a| !**a).count();
    if !unanch.is_empty() {
        let mut y = vec![0.0f64; n];
        for &k in &unanch {
            y[2 * k] = 1.0;
        }
        let normalise = |y: &mut [f64]| {
            let mut nrm: std::collections::HashMap<u32, f64> = std::collections::HashMap::new();
            for &k in &unanch {
                *nrm.entry(root[k]).or_default() += free_mass[k] * (y[2 * k] * y[2 * k] + y[2 * k + 1] * y[2 * k + 1]);
            }
            for &k in &unanch {
                let s = nrm[&root[k]].sqrt().max(1e-300);
                y[2 * k] /= s;
                y[2 * k + 1] /= s;
            }
        };
        normalise(&mut y);
        crate::progress::stage("field.eig");
        for it in 0..p.eig_iters {
            crate::progress::tick(it, p.eig_iters);
            let mut r = faer::Mat::<f64>::zeros(n, 1);
            for &k in &unanch {
                r[(2 * k, 0)] = free_mass[k] * y[2 * k];
                r[(2 * k + 1, 0)] = free_mass[k] * y[2 * k + 1];
            }
            let mut s = r;
            llt.solve_in_place(&mut s);
            let mut ny: Vec<f64> = (0..n).map(|i| s[(i, 0)]).collect();
            normalise(&mut ny);
            // fix the arbitrary global phase per component (deterministic: first face real positive) before comparing
            let delta: f64 = unanch.iter().map(|&k| (ny[2 * k] - y[2 * k]).abs() + (ny[2 * k + 1] - y[2 * k + 1]).abs()).fold(0.0, f64::max);
            y = ny;
            st.eig_iterations = it + 1;
            if delta < 1e-12 {
                break;
            }
        }
        for &k in &unanch {
            xs[2 * k] = y[2 * k];
            xs[2 * k + 1] = y[2 * k + 1];
        }
    }
    for f in 0..nf {
        if idx[f] != u32::MAX {
            let k = idx[f] as usize;
            z[f] = C { re: xs[2 * k], im: xs[2 * k + 1] };
        }
    }
    st.seconds_solve = t2.elapsed().as_secs_f64();
    Ok((z, st))
}

/// Ordered fans around each vertex: (vertex, faces in CCW order, closed). A non-manifold (pinch) vertex has several.
pub fn vertex_fans(m: &TriMesh) -> Vec<(u32, Vec<u32>, bool)> {
    let mut dir: std::collections::HashMap<(u32, u32), u32> = std::collections::HashMap::with_capacity(3 * m.n_faces());
    let mut vf: Vec<Vec<u32>> = vec![Vec::new(); m.n_verts()];
    for (f, t) in m.triangles.iter().enumerate() {
        for k in 0..3 {
            dir.insert((t[k], t[(k + 1) % 3]), f as u32);
            vf[t[k] as usize].push(f as u32);
        }
    }
    // for face f containing v: f = (v, a, b) in rotation; the next face CCW around v holds the directed edge v -> b
    let next = |v: u32, f: u32| -> Option<u32> {
        let t = m.triangles[f as usize];
        let k = t.iter().position(|&x| x == v)?;
        let b = t[(k + 2) % 3];
        dir.get(&(v, b)).copied()
    };
    let prev = |v: u32, f: u32| -> Option<u32> {
        let t = m.triangles[f as usize];
        let k = t.iter().position(|&x| x == v)?;
        let a = t[(k + 1) % 3];
        dir.get(&(a, v)).copied()
    };
    let mut out = Vec::new();
    for v in 0..m.n_verts() as u32 {
        let mut seen: std::collections::HashSet<u32> = std::collections::HashSet::new();
        for &f0 in &vf[v as usize] {
            if seen.contains(&f0) {
                continue;
            }
            // rewind to the fan's start if open
            let mut start = f0;
            let mut closed = false;
            let mut guard = 0;
            while let Some(pf) = prev(v, start) {
                if pf == f0 {
                    closed = true;
                    break;
                }
                start = pf;
                guard += 1;
                if guard > vf[v as usize].len() {
                    break;
                }
            }
            if closed {
                start = f0;
            }
            let mut fan = vec![start];
            seen.insert(start);
            let mut cur = start;
            loop {
                match next(v, cur) {
                    Some(nf) if nf == start => {
                        closed = true;
                        break;
                    }
                    Some(nf) if !seen.contains(&nf) => {
                        seen.insert(nf);
                        fan.push(nf);
                        cur = nf;
                    }
                    _ => {
                        closed = false;
                        break;
                    }
                }
            }
            out.push((v, fan, closed));
        }
    }
    out
}

fn wrap_quarter(a: f64) -> f64 {
    // to (-pi/4, pi/4]
    let mut x = (a + FRAC_PI_4).rem_euclid(FRAC_PI_2) - FRAC_PI_4;
    if x <= -FRAC_PI_4 {
        x += FRAC_PI_2;
    }
    x
}

/// Field angle per face (radians, in the face frame): arg(z) / 4.
pub fn field_angles(z: &[C]) -> Vec<f64> {
    z.iter().map(|c| c.arg() / 4.0).collect()
}

/// Singularities: (vertex, index x 4) for every closed fan with a non-zero index.
pub fn singularities(m: &TriMesh, fr: &Frames, theta: &[f64]) -> Vec<(u32, i32)> {
    let fans = vertex_fans(m);
    let mut out = Vec::new();
    for (v, fan, closed) in fans {
        if !closed || fan.len() < 3 {
            continue;
        }
        // M3 carry-in (V-FYMESHER-M2.3): a degenerate face has a zero frame, so its fan has no index
        if fan.iter().any(|&f| fr.degenerate.get(f as usize).copied().unwrap_or(false)) {
            continue;
        }
        let pv = m.positions[v as usize];
        let mut sum = 0.0;
        let mut ang = 0.0;
        for (j, &f) in fan.iter().enumerate() {
            let g = fan[(j + 1) % fan.len()];
            let t = m.triangles[f as usize];
            let k = t.iter().position(|&x| x == v).unwrap();
            let (a, b) = (m.positions[t[(k + 1) % 3] as usize], m.positions[t[(k + 2) % 3] as usize]);
            let (da, db) = (normalize(sub(a, pv)), normalize(sub(b, pv)));
            ang += dot(da, db).clamp(-1.0, 1.0).acos();
            // crossing f -> g over the spoke v -> b
            let d = sub(b, pv);
            let (tf, tg) = (angle_in(fr, f as usize, d), angle_in(fr, g as usize, d));
            sum += wrap_quarter(theta[g as usize] - (theta[f as usize] - tf + tg));
        }
        let idx = (4.0 * (sum + TAU - ang) / TAU).round() as i32;
        if idx != 0 {
            out.push((v, idx));
        }
    }
    out
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct AlignStats {
    pub faces: usize,
    pub mean_deg: f64,
    pub p50_deg: f64,
    pub p95_deg: f64,
    pub p99_deg: f64,
    pub max_deg: f64,
    pub share_over_2deg: f64,
}

fn align_stats(mut v: Vec<f64>) -> AlignStats {
    if v.is_empty() {
        return AlignStats::default();
    }
    v.sort_by(f64::total_cmp);
    let q = |p: f64| v[((p * (v.len() - 1) as f64).round() as usize).min(v.len() - 1)];
    AlignStats {
        faces: v.len(),
        mean_deg: v.iter().sum::<f64>() / v.len() as f64,
        p50_deg: q(0.5),
        p95_deg: q(0.95),
        p99_deg: q(0.99),
        max_deg: *v.last().unwrap(),
        share_over_2deg: v.iter().filter(|&&x| x > 2.0).count() as f64 / v.len() as f64,
    }
}

/// Alignment error on crease faces (faces next to a feature edge of `fs`). Per face, the error is the smallest over
/// its feature edges (a face between two creases that meet at an angle can follow only one of them, unless they are
/// perpendicular): `raw` against the edge's own direction, `chord` against the chain chord (`hops` edges each way) the
/// constraint uses, which is the crease's direction without the working copy's zig-zag.
pub fn alignment_errors(m: &TriMesh, et: &EdgeTable, fr: &Frames, fs: &FeatureSet, theta: &[f64], hops: usize) -> (AlignStats, AlignStats) {
    let tang = feature_tangents(m, fs, hops);
    let nf = m.n_faces();
    let (mut raw, mut chord) = (vec![f64::INFINITY; nf], vec![f64::INFINITY; nf]);
    for e in 0..et.len() {
        let (a, b) = crate::edges::unkey(et.keys[e]);
        let Some(&t) = tang.get(&(a, b)) else { continue };
        let d = sub(m.positions[b as usize], m.positions[a as usize]);
        for &i in et.incidences(e) {
            let f = (i >> 2) as usize;
            raw[f] = raw[f].min(wrap_quarter(theta[f] - angle_in(fr, f, d)).abs().to_degrees());
            chord[f] = chord[f].min(wrap_quarter(theta[f] - angle_in(fr, f, t)).abs().to_degrees());
        }
    }
    let keep = |v: Vec<f64>| v.into_iter().filter(|x| x.is_finite()).collect::<Vec<_>>();
    (align_stats(keep(raw)), align_stats(keep(chord)))
}

/// rework-1 gate split: chord alignment on single-chain faces (exactly one chain feature edge) vs multi-edge faces
/// (two or more; junctions and corners, exempt in the revised gate). Returns (single, multi).
pub fn alignment_split(m: &TriMesh, et: &EdgeTable, fr: &Frames, fs: &FeatureSet, theta: &[f64], hops: usize) -> (AlignStats, AlignStats) {
    let tang = feature_tangents(m, fs, hops);
    let nf = m.n_faces();
    let mut cnt = vec![0u32; nf];
    let mut chord = vec![f64::INFINITY; nf];
    for e in 0..et.len() {
        let (a, b) = crate::edges::unkey(et.keys[e]);
        let Some(&t) = tang.get(&(a, b)) else { continue };
        for &i in et.incidences(e) {
            let f = (i >> 2) as usize;
            cnt[f] += 1;
            chord[f] = chord[f].min(wrap_quarter(theta[f] - angle_in(fr, f, t)).abs().to_degrees());
        }
    }
    let single = (0..nf).filter(|&f| cnt[f] == 1).map(|f| chord[f]).collect();
    let multi = (0..nf).filter(|&f| cnt[f] >= 2).map(|f| chord[f]).collect();
    (align_stats(single), align_stats(multi))
}

/// Prescribed poles: hard 1-ring patterns (see the module doc). Returns (applied, skipped reasons).
pub fn apply_poles(m: &TriMesh, fr: &Frames, c: &mut Constraints, z1: &[C], poles: &[crate::guides::Pole]) -> (usize, Vec<String>) {
    if poles.is_empty() || m.n_faces() == 0 {
        return (0, Vec::new());
    }
    let bvh = crate::bvh::Bvh::from_mesh(m);
    let fans = vertex_fans(m);
    let mut by_v: std::collections::HashMap<u32, Vec<usize>> = std::collections::HashMap::new();
    for (i, (v, _, _)) in fans.iter().enumerate() {
        by_v.entry(*v).or_default().push(i);
    }
    let (mut applied, mut skipped) = (0, Vec::new());
    for (pi, pole) in poles.iter().enumerate() {
        let Some(h) = bvh.closest(pole.position) else { continue };
        let t = m.triangles[h.prim as usize];
        let v = *t.iter().min_by(|&&a, &&b| dist(m.positions[a as usize], h.point).total_cmp(&dist(m.positions[b as usize], h.point))).unwrap();
        let fi = by_v[&v].iter().copied().find(|&i| fans[i].1.contains(&h.prim)).unwrap_or(by_v[&v][0]);
        let (_, fan, closed) = &fans[fi];
        if !closed {
            skipped.push(format!("pole {pi}: vertex {v} is on a boundary"));
            continue;
        }
        if fan.iter().any(|&f| c.hard[f as usize].is_some()) {
            skipped.push(format!("pole {pi}: vertex {v}'s ring touches a constrained face"));
            continue;
        }
        let k = (4.0 - pole.valence as f64) / 4.0;
        let pv = m.positions[v as usize];
        let nfan = fan.len();
        let mut spoke = Vec::with_capacity(nfan); // spoke j = v -> a of face j = (v, a, b)
        let mut corner = Vec::with_capacity(nfan);
        for &f in fan {
            let tt = m.triangles[f as usize];
            let kk = tt.iter().position(|&x| x == v).unwrap();
            let (a, b) = (m.positions[tt[(kk + 1) % 3] as usize], m.positions[tt[(kk + 2) % 3] as usize]);
            spoke.push(sub(a, pv));
            corner.push(dot(normalize(sub(a, pv)), normalize(sub(b, pv))).clamp(-1.0, 1.0).acos());
        }
        let defect = TAU - corner.iter().sum::<f64>();
        let d = (TAU * k - defect) / nfan as f64;
        let mut gamma = vec![0.0; nfan];
        for j in 1..nfan {
            gamma[j] = gamma[j - 1] - corner[j - 1] + d;
        }
        let base: Vec<f64> = fan.iter().enumerate().map(|(j, &f)| angle_in(fr, f as usize, spoke[j]) + gamma[j]).collect();
        // best rotation c against the first solve: maximise Re sum z1 conj(exp(4i(base + c)))
        let mut s = C { re: 0.0, im: 0.0 };
        for (j, &f) in fan.iter().enumerate() {
            let zf = z1[f as usize];
            let b = C::cis(-4.0 * base[j]);
            s = s.add(C { re: zf.re * b.re - zf.im * b.im, im: zf.re * b.im + zf.im * b.re });
        }
        let crot = if s.abs() > 0.0 { s.arg() / 4.0 } else { 0.0 };
        for (j, &f) in fan.iter().enumerate() {
            c.hard[f as usize] = Some(C::cis(4.0 * (base[j] + crot)));
        }
        applied += 1;
    }
    (applied, skipped)
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct FieldReport {
    pub faces: usize,
    pub euler: i64,
    pub closed: bool,
    pub euler_min_singularities: usize,
    pub singularities: usize,
    pub singularities_pos: usize,
    pub singularities_neg: usize,
    /// With a proxy: the transferred field's singularity count measured on the original (crumpled) geometry.
    pub singularities_on_original: usize,
    pub index_sum_quarters: i64,
    pub hard_feature_faces: usize,
    pub conflict_faces: usize,
    pub soft_curv_faces: usize,
    pub stroke_faces: usize,
    pub poles_applied: usize,
    pub poles_skipped: Vec<String>,
    pub skipped_inconsistent_edges: usize,
    /// rework-2: degenerate faces (`Frames::degenerate`; zero frame, no dual edge, floored mass).
    pub degenerate_faces: usize,
    /// Crease faces = faces next to a chain feature edge (the hard-constrained creases): error against the edge's own
    /// direction (raw) and against the chain chord the constraint uses.
    pub align_raw: AlignStats,
    pub align_chord: AlignStats,
    /// rework-1: chord alignment on single-chain faces / on multi-edge faces.
    pub align_chord_single: AlignStats,
    pub align_chord_multi: AlignStats,
    /// Every feature edge incl. clusters, against the edge's own direction (cluster edges point every way: context only).
    pub align_all_raw: AlignStats,
    pub chain_edges: usize,
    pub cluster_edges: usize,
    pub cluster_faces: usize,
    pub solve: SolveStats,
    pub seconds_constraints: f64,
    pub seconds_total: f64,
}

/// The whole S4 stage: frames, constraints (+ poles), solve, singularities, alignment report.
pub struct CrossField {
    pub frames: Frames,
    pub z: Vec<C>,
    pub theta: Vec<f64>,
    pub singularities: Vec<(u32, i32)>,
    pub constraints: Constraints,
}

impl CrossField {
    /// One world-space representative direction per face.
    pub fn directions(&self) -> Vec<V3> {
        (0..self.theta.len()).map(|f| add(scale(self.frames.e1[f], self.theta[f].cos()), scale(self.frames.e2[f], self.theta[f].sin()))).collect()
    }
}

/// Taubin lambda|mu smoothing with umbrella weights (lambda 0.5, mu -0.53), `iters` lambda+mu pairs.
pub fn taubin(m: &TriMesh, iters: usize) -> TriMesh {
    let mut nb: Vec<Vec<u32>> = vec![Vec::new(); m.n_verts()];
    for &(a, b) in &m.edges() {
        nb[a as usize].push(b);
        nb[b as usize].push(a);
    }
    let mut p = m.positions.clone();
    for _ in 0..iters {
        for f in [0.5, -0.53] {
            let q: Vec<V3> = (0..p.len())
                .map(|v| {
                    if nb[v].is_empty() {
                        return p[v];
                    }
                    let mut c = [0.0; 3];
                    for &u in &nb[v] {
                        c = add(c, p[u as usize]);
                    }
                    let c = scale(c, 1.0 / nb[v].len() as f64);
                    add(p[v], scale(sub(c, p[v]), f))
                })
                .collect();
            p = q;
        }
    }
    TriMesh::new(p, m.triangles.clone())
}

pub fn cross_field(m0: &TriMesh, fs: &FeatureSet, guides: Option<&crate::Guides>, p: &FieldParams) -> crate::Result<(CrossField, FieldReport)> {
    crate::progress::stage("field");
    let t0 = std::time::Instant::now();
    let proxy = if p.proxy_smooth > 0 { Some(taubin(m0, p.proxy_smooth)) } else { None };
    let m = proxy.as_ref().unwrap_or(m0);
    let et = EdgeTable::build(&m.triangles);
    let fr = frames(m, &et);
    let mut c = build_constraints(m, &et, &fr, fs, guides, p);
    let tc = t0.elapsed().as_secs_f64();
    let (mut z, mut st) = solve(&fr, &c, p)?;
    let mut rep = FieldReport::default();
    if p.poles {
        if let Some(g) = guides {
            if !g.poles.is_empty() {
                let (a, s) = apply_poles(m, &fr, &mut c, &z, &g.poles);
                rep.poles_applied = a;
                rep.poles_skipped = s;
                if a > 0 {
                    let (z2, st2) = solve(&fr, &c, p)?;
                    z = z2;
                    st = st2;
                }
            }
        }
    }
    let mut theta = field_angles(&z);
    let sing = singularities(m, &fr, &theta);
    let topo = crate::topology_report(m);
    let mut fr = fr;
    if proxy.is_some() {
        // project each proxy face's cross direction into the original face
        let et0 = EdgeTable::build(&m0.triangles);
        let fr0 = frames(m0, &et0);
        for f in 0..theta.len() {
            let d = add(scale(fr.e1[f], theta[f].cos()), scale(fr.e2[f], theta[f].sin()));
            theta[f] = angle_in(&fr0, f, d);
        }
        rep.singularities_on_original = singularities(m0, &fr0, &theta).len();
        fr = fr0;
    }
    let m = m0;
    let (chain, _) = split_clusters(m, fs, if p.w_cluster > 0.0 { p.cluster_hops } else { 0 });
    let (ar, ac) = alignment_errors(m, &et, &fr, &chain, &theta, p.tangent_hops);
    let (aall, _) = alignment_errors(m, &et, &fr, fs, &theta, 0);
    let (asg, amu) = alignment_split(m, &et, &fr, &chain, &theta, p.tangent_hops);
    rep.align_chord_single = asg;
    rep.align_chord_multi = amu;
    rep.faces = m.n_faces();
    rep.euler = topo.euler;
    rep.closed = topo.closed_manifold;
    rep.euler_min_singularities = (4 * topo.euler.unsigned_abs()) as usize;
    rep.singularities = sing.len();
    rep.singularities_pos = sing.iter().filter(|s| s.1 > 0).count();
    rep.singularities_neg = sing.iter().filter(|s| s.1 < 0).count();
    rep.index_sum_quarters = sing.iter().map(|s| s.1 as i64).sum();
    rep.hard_feature_faces = c.hard_feature_faces;
    rep.conflict_faces = c.conflict_faces;
    rep.soft_curv_faces = c.soft_curv_faces;
    rep.stroke_faces = c.stroke_faces;
    rep.skipped_inconsistent_edges = fr.skipped_inconsistent;
    rep.degenerate_faces = fr.degenerate.iter().filter(|&&d| d).count();
    rep.align_raw = ar;
    rep.align_all_raw = aall;
    rep.cluster_faces = c.cluster_faces;
    rep.cluster_edges = c.cluster_edges;
    rep.chain_edges = chain.edges.len();
    rep.align_chord = ac;
    rep.solve = st;
    rep.seconds_constraints = tc;
    rep.seconds_total = t0.elapsed().as_secs_f64();
    Ok((CrossField { frames: fr, z, theta, singularities: sing, constraints: c }, rep))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::primitives::*;

    fn fine_cube(edge: f64) -> TriMesh {
        crate::remesh_isotropic(&cube(), &crate::IsotropicParams { target_edge: edge, ..Default::default() }, None).unwrap().0
    }

    #[test]
    fn index_sign_on_a_flat_disc() {
        // a +1/4 field (direction angle = phi / 4 around the centre) on a fine flat grid: index +1 at the centre vertex
        let g = grid(20);
        let m = TriMesh::new(g.positions.iter().map(|p| [p[0] - 0.5, p[1] - 0.5, p[2]]).collect(), g.triangles.clone());
        let et = EdgeTable::build(&m.triangles);
        let fr = frames(&m, &et);
        for k in [1i32, -1] {
            let theta: Vec<f64> = (0..m.n_faces())
                .map(|f| {
                    let (a, b, c) = m.tri(f);
                    let cen = scale(add(add(a, b), c), 1.0 / 3.0);
                    let world = k as f64 / 4.0 * cen[1].atan2(cen[0]);
                    let d = [world.cos(), world.sin(), 0.0];
                    angle_in(&fr, f, d)
                })
                .collect();
            let s = singularities(&m, &fr, &theta);
            let centre = s.iter().filter(|(v, _)| norm(m.positions[*v as usize]) < 1e-9).map(|x| x.1).collect::<Vec<_>>();
            assert_eq!(centre, vec![k], "k {k}: {s:?}");
            assert_eq!(s.len(), 1, "k {k}: {s:?}");
        }
    }

    #[test]
    fn cube_with_creases_has_exactly_the_8_corners() {
        let m = fine_cube(0.08);
        let fs = crate::detect_features(&m, 30.0);
        let (cf, rep) = cross_field(&m, &fs, None, &FieldParams::default()).unwrap();
        assert_eq!(rep.singularities, 8, "{:?}", cf.singularities);
        for (v, i) in &cf.singularities {
            let p = m.positions[*v as usize];
            assert_eq!(*i, 1);
            assert!(p.iter().all(|x| (x.abs() - 0.5).abs() < 1e-9), "singularity off a corner: {p:?}");
        }
        assert!(rep.align_raw.max_deg < 1e-6, "{:?}", rep.align_raw);
        assert_eq!(rep.index_sum_quarters, 8);
    }

    #[test]
    fn sphere_smoothest_field_sums_to_euler() {
        let s = icosphere(1.0, 3);
        let fs = FeatureSet::default();
        let p = FieldParams { w_curv: 0.0, ..Default::default() };
        let (_, rep) = cross_field(&s, &fs, None, &p).unwrap();
        assert_eq!(rep.solve.unanchored_components, 1);
        assert_eq!(rep.index_sum_quarters, 8); // chi = 2
        // the icosphere's smallest eigenvector: +1/4 at the 12 valence-5 vertices' region, compensated (measured 10 + / 2 -)
        assert!(rep.singularities >= 8 && rep.singularities <= 12, "{rep:?}");
    }

    #[test]
    fn prescribed_pole_lands_on_its_vertex() {
        let s = icosphere(1.0, 3);
        let fs = FeatureSet::default();
        let g: crate::Guides = serde_json::from_str(r#"{"version":1,"poles":[{"position":[0,0,1],"valence":5},{"position":[0,0,-1],"valence":3}]}"#).unwrap();
        let (cf, rep) = cross_field(&s, &fs, Some(&g), &FieldParams { w_curv: 0.0, ..Default::default() }).unwrap();
        assert_eq!(rep.poles_applied, 2, "{:?}", rep.poles_skipped);
        let at = |q: V3| cf.singularities.iter().find(|(v, _)| dist(s.positions[*v as usize], q) < 1e-6).map(|x| x.1);
        assert_eq!(at([0.0, 0.0, 1.0]), Some(-1));
        assert_eq!(at([0.0, 0.0, -1.0]), Some(1));
        assert_eq!(rep.index_sum_quarters, 8);
    }

    #[test]
    fn flow_stroke_turns_the_field() {
        // flat grid, no features: a diagonal flow stroke makes the field follow it (45 degrees to the grid)
        let g = grid(12);
        let fs = FeatureSet::default();
        let gd: crate::Guides = serde_json::from_str(r#"{"version":1,"strokes":[{"id":"d","kind":"flow","points":[[0.1,0.1,0],[0.9,0.9,0]]}]}"#).unwrap();
        let (cf, rep) = cross_field(&g, &fs, Some(&gd), &FieldParams::default()).unwrap();
        assert!(rep.stroke_faces > 5);
        for d in cf.directions() {
            let a = d[1].atan2(d[0]);
            let off = wrap_quarter(a - FRAC_PI_4).abs().to_degrees();
            assert!(off < 1e-6, "{off}");
        }
    }

    fn prism(n: usize, h: usize) -> TriMesh {
        let mut pos = Vec::new();
        for j in 0..=h {
            for i in 0..n {
                let a = TAU * i as f64 / n as f64;
                pos.push([0.3 * a.cos(), 0.3 * a.sin(), j as f64 * 0.8 / h as f64]);
            }
        }
        let mut tris = Vec::new();
        for j in 0..h {
            for i in 0..n {
                let (a, b, c, d) = (j * n + i, j * n + (i + 1) % n, (j + 1) * n + i, (j + 1) * n + (i + 1) % n);
                tris.push([a as u32, b as u32, d as u32]);
                tris.push([a as u32, d as u32, c as u32]);
            }
        }
        TriMesh::new(pos, tris)
    }

    /// V-FYMESHER-M2 solver bug (i): soft weights were A_f / mean area, so their sum grew as O(N) against the O(1)
    /// Dirichlet energy (the screening length shrank with resolution). With A_f / total area the sum is resolution-free.
    #[test]
    fn soft_weights_do_not_grow_with_resolution() {
        let sum = |m: &TriMesh| {
            let et = EdgeTable::build(&m.triangles);
            let fr = frames(m, &et);
            let c = build_constraints(m, &et, &fr, &FeatureSet::default(), None, &FieldParams::default());
            c.soft.iter().map(|s| s.0).sum::<f64>()
        };
        let (s1, s4) = (sum(&prism(48, 20)), sum(&prism(96, 40)));
        assert!(s1 > 0.0);
        assert!((s4 / s1 - 1.0).abs() < 0.05, "soft weight sum {s1} -> {s4} at 4x the faces");
    }

    #[test]
    fn curvature_aligns_a_cylinder() {
        // an open cylinder (radius 0.3) without features: the field follows the axis / the circles
        let (n, h) = (48usize, 20usize);
        let mut pos = Vec::new();
        for j in 0..=h {
            for i in 0..n {
                // rows aligned (a prism: developable, every interior vertex flat). A staggered (antiprism) strip has
                // vertex curvature and its smoothest field twists by ~2 degrees on its own (measured)
                let a = TAU * i as f64 / n as f64;
                pos.push([0.3 * a.cos(), 0.3 * a.sin(), j as f64 * 0.04]);
            }
        }
        let mut tris = Vec::new();
        for j in 0..h {
            for i in 0..n {
                let (a, b, c, d) = (j * n + i, j * n + (i + 1) % n, (j + 1) * n + i, (j + 1) * n + (i + 1) % n);
                tris.push([a as u32, b as u32, d as u32]);
                tris.push([a as u32, d as u32, c as u32]);
            }
        }
        let m = TriMesh::new(pos, tris);
        let fs = FeatureSet::default(); // boundary circles left out on purpose
        let (cf, _) = cross_field(&m, &fs, None, &FieldParams::default()).unwrap();
        let mut worst: f64 = 0.0;
        for (f, d) in cf.directions().iter().enumerate() {
            let (a, b, c) = m.tri(f);
            let cen = scale(add(add(a, b), c), 1.0 / 3.0);
            let tang = normalize([-cen[1], cen[0], 0.0]);
            let e = dot(*d, tang).abs().max(d[2].abs()); // aligned with the circle or the axis
            worst = worst.max(e.clamp(-1.0, 1.0).acos().to_degrees());
        }
        assert!(worst < 2.0, "worst {worst}");
    }

    /// A sphere plus a closed 4-face tetrahedron whose vertices sit `edge` apart around one point (0 = all coincident:
    /// zero-area faces, the crate's f32 confetti from V-FYMESHER-M2.2 item (2)).
    pub(crate) fn sphere_with_confetti(edge: f64) -> TriMesh {
        let s = icosphere(1.0, 3);
        let mut pos = s.positions.clone();
        let mut tris = s.triangles.clone();
        let o = pos.len() as u32;
        let c = [0.42026594281196594, 0.06959804892539978, 0.29835647344589233];
        for d in [[0.0, 0.0, 0.0], [edge, 0.0, 0.0], [0.0, edge, 0.0], [0.0, 0.0, edge]] {
            pos.push(add(c, d));
        }
        for t in [[0u32, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]] {
            tris.push([o + t[0], o + t[1], o + t[2]]);
        }
        TriMesh::new(pos, tris)
    }

    /// Red first (rework-2, V-FYMESHER-M2.2 MUST (M1)): zero-area faces (mass 0, dual weights 0 / NaN frames) must not
    /// stop the Cholesky (was NonPositivePivot) nor put NaN into the field; with and without features.
    /// M3 carry-in (V-FYMESHER-M2.3): a fan that contains a degenerate face has no meaningful index; it is skipped.
    #[test]
    fn singularities_skip_degenerate_fans() {
        let m = sphere_with_confetti(0.0);
        let o = icosphere(1.0, 3).positions.len() as u32;
        let (cf, _) = cross_field(&m, &FeatureSet::default(), None, &FieldParams::default()).unwrap();
        let s = singularities(&m, &cf.frames, &cf.theta);
        assert!(s.iter().all(|&(v, _)| v < o), "singularity reported on a degenerate fan: {:?}", s.iter().filter(|x| x.0 >= o).collect::<Vec<_>>());
        assert_eq!(s.iter().map(|x| x.1 as i64).sum::<i64>(), 8, "sphere: index sum 4 x chi");
    }

    #[test]
    fn far_flung_flow_stroke_is_sampled_with_a_bounded_count() {
        // a validated stroke point can be 1e30 away (guides accept |x| <= f32::MAX): the sampling count per segment
        // used to be length / mean edge length (~1e31, a hang); it is now capped
        let g = grid(12);
        let gd: crate::Guides = serde_json::from_str(r#"{"version":1,"strokes":[{"id":"far","kind":"flow","points":[[0.1,0.1,0],[1e30,0.5,0]]}]}"#).unwrap();
        gd.validate().unwrap();
        let (cf, _) = cross_field(&g, &FeatureSet::default(), Some(&gd), &FieldParams::default()).unwrap();
        assert!(cf.z.iter().all(|z| z.re.is_finite() && z.im.is_finite()), "non-finite z");
    }

    #[test]
    fn degenerate_zero_area_component_solves_finite() {
        let m = sphere_with_confetti(0.0);
        for fs in [FeatureSet::default(), crate::detect_features(&m, 35.0)] {
            let (cf, rep) = cross_field(&m, &fs, None, &FieldParams::default()).expect("solve must not fail on zero-area faces");
            assert!(cf.z.iter().all(|z| z.re.is_finite() && z.im.is_finite()), "non-finite z");
            assert!(cf.theta.iter().all(|t| t.is_finite()), "non-finite theta");
            assert!(rep.align_raw.mean_deg.is_finite());
        }
    }
}
