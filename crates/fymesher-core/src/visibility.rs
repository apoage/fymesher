//! V1 visibility: a per-face visibility score as a reusable product, and the "hidden share" of a mesh.
//!
//! AI-generated props are often watertight blobs whose inner skins and enclosed parts are never seen. `clean`
//! decides keep / drop from a quick escape test and throws the evidence away; this module measures it.
//!
//! **Score.** A set D of *view directions* (unit vectors pointing from the mesh towards a camera at infinity):
//! the full sphere (default: `dirs / 2` Fibonacci directions on a hemisphere plus their negations, rotated as a
//! whole by a rotation derived from `seed`), a cone around an axis (`dirs` Fibonacci directions in the spherical
//! cap), or an explicit list. For a face f with unit normal n and centroid c, and a view v in D:
//! - v is on the face's **outer** side when dot(v, n) > 0, on its **inner** side when dot(v, n) < 0 (grazing views,
//!   dot = 0, count for neither);
//! - f is **seen from v** when the ray c + s * eps * n + t * v (s = +1 outer, -1 inner, t > 0) hits nothing of the
//!   mesh (it escapes: f is the first hit seen from that camera). eps defaults to [`EPS_REL`] x the bounding-box
//!   diagonal of the faces' vertices (relative, so the result does not depend on the mesh's units); an explicit
//!   `eps` is absolute. A relative eps cannot resolve gaps between surfaces thinner than about eps: set it
//!   explicitly for such meshes.
//!
//! **Robustness (FYM-V1b).** The f32 ray test ([`Bvh::occluded_world_slack`]) runs on the mesh *recentred* on its
//! bounding-box centre (computed and subtracted in f64), so the result does not depend on where the mesh sits: f32
//! carries ~7 significant digits of the coordinates, which at +1e6 is coarser than a typical shell gap. Rays must
//! not leak through the cracks of a closed surface (an f32 test is not watertight: a ray through an edge shared by
//! two triangles can miss both by rounding). Near the edges the hit is therefore decided in f64 with every
//! triangle grown by the WORLD length `slack = `[`RAY_SLACK_REL`]` x diagonal` perpendicular to each edge, in its
//! plane. Derivation: for the triangle (a, b, c) with e1 = b - a, e2 = c - a, the barycentric weight u of b is the
//! signed distance of the crossing point from the line a-c divided by the height h_b = |e1 x e2| / |e2| (e2 is
//! parallel to that line, a step of e1 moves h_b away from it); likewise v (weight of c) with h_c = |e1 x e2| / |e1|
//! and w = 1 - u - v (weight of a) with h_a = |e1 x e2| / |c - b|. So u >= -slack / h_b, v >= -slack / h_c,
//! w >= -slack / h_a is the triangle with each edge moved out by exactly `slack`. **Bound:** a ray counts as blocked
//! by a triangle only if it crosses the triangle's plane within `slack` of an edge line on the outside, i.e. within
//! slack / sin(alpha / 2) of the triangle near a vertex of angle alpha (slack itself along an edge): 1e-9 x the
//! diagonal, independent of the triangle's size (the old barycentric 1e-5 band was 1e-5 x the triangle's height:
//! 10 mm beside a triangle 1000 units tall). Crack closure: the crossing point of a ray through a shared edge is
//! off by ~1e-16 x the coordinates / |cos(incidence)| in f64, far below `slack` unless the ray grazes the surface
//! at |cos| < ~1e-6; the f32 tier hands the strip |u|, |v|, |w| < [`crate::bvh::PREFILTER_BAND`] to the f64 test,
//! which covers the f32 error for every triangle taller than ~1e-4 x the diagonal.
//!
//! H = the most views one side of a face can face: `dirs / 2` for the full sphere (antipodal pairs: exactly half of
//! D lies in every open hemisphere whose boundary contains no view), the number of cone views with dot(v, axis) > 0
//! for a cone (= `dirs` for a half angle <= 90 degrees), and for an explicit list the number of listed views (the
//! score is then the fraction of the listed cameras that see the face).
//! `outer = min(1, #seen outer views / H)`, `inner = min(1, #seen inner views / H)`,
//! `score = min(1, (#seen outer + #seen inner) / H)`: the fraction of the views a fully exposed one-sided face gets.
//! A convex closed mesh has score = outer = 1, inner = 0 on every face (full sphere); a face inside a closed shell
//! has 0. Degenerate faces (zero area or a repeated vertex) and, with `ground_z`, faces whose three vertices all
//! lie within `ground_tol` of the plane z = ground_z have score 0 and cast no extra rays.
//!
//! Deterministic: no RNG state, one global direction set (a face's score depends only on its own geometry and the
//! rest of the mesh, never on its index or the thread count), faces visited in Morton order of their centroids
//! (BVH locality) and the results scattered back by index.

use crate::bvh::Bvh;
use crate::clean::{degen_area, face_nc, morton_order};
use crate::edges::{self, EdgeTable};
use crate::math::*;
use crate::mesh::TriMesh;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Which camera directions count.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ViewSet {
    /// Every direction (antipodal pairs).
    #[default]
    Sphere,
    /// Directions within `half_angle_deg` of `axis` (axis = from the mesh towards the camera; z up: [0,0,1]).
    Cone { axis: V3, half_angle_deg: f64 },
    /// An explicit list of view directions (from the mesh towards each camera); `dirs` is ignored and the score is
    /// the fraction of these cameras that see the face.
    Views { dirs: Vec<V3> },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VisParams {
    /// Number of view directions (sphere: even, antipodal pairs, 2..=[`MAX_DIRS`]; cone: 1..=[`MAX_DIRS`]). Ignored
    /// for `Views` (at most [`MAX_DIRS`] listed).
    pub dirs: usize,
    /// Rotates the direction set (sphere: a uniform rotation; cone: a spin about the axis).
    pub seed: u64,
    /// Ray origin offset along the face normal, absolute (mesh units). None (default): [`EPS_REL`] x the bounding-box
    /// diagonal of the faces' vertices ([`Visibility::eps`] reports the value used).
    pub eps: Option<f64>,
    pub views: ViewSet,
    /// Ground plane z: faces with all three vertices within `ground_tol` of it get score 0 (off when None).
    pub ground_z: Option<f64>,
    pub ground_tol: f64,
}

impl Default for VisParams {
    fn default() -> Self {
        VisParams { dirs: 64, seed: 20261201, eps: None, views: ViewSet::Sphere, ground_z: None, ground_tol: 0.01 }
    }
}

/// Per-face visibility (one entry per input face, input order).
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Visibility {
    /// min(1, (seen outer + seen inner views) / H)
    pub score: Vec<f32>,
    /// min(1, seen outer views / H)
    pub outer: Vec<f32>,
    /// min(1, seen inner views / H)
    pub inner: Vec<f32>,
    /// |D|, the number of view directions used
    pub directions: usize,
    /// H, the normaliser (the most views one side of a face can face)
    pub views_per_side_max: usize,
    pub degenerate_faces: usize,
    pub ground_faces: usize,
    /// the ray origin offset used (mesh units)
    pub eps: f64,
    /// true when `eps` was derived from the bounding-box diagonal ([`EPS_REL`]), false when given
    pub eps_relative: bool,
    /// the world-space slack of the ray test used ([`RAY_SLACK_REL`] x the diagonal; mesh units)
    pub ray_slack: f64,
}

/// Default ray origin offset: `EPS_REL` x the bounding-box diagonal.
pub const EPS_REL: f64 = 1e-4;

/// World-space slack of the ray-triangle test, relative to the bounding-box diagonal ([`Bvh::occluded_world_slack`];
/// derivation and bound in the module docs): closes the cracks along shared edges through which an f32 ray could
/// escape a closed shell (measured on main 3e4d4d9 without any slack: 1 of 81,920 and 35 of 1,310,720 inner-shell
/// faces of a double-shell icosphere were "seen").
pub const RAY_SLACK_REL: f64 = 1e-9;

/// The most view directions (`dirs`, the cone's `dirs` and the length of an explicit list): 64 x the default, so
/// at most 64 x the default run time.
pub const MAX_DIRS: usize = 4096;

/// Bytes of per-face working memory of [`face_visibility`] on top of the mesh and its BVH (documented, tested):
/// Morton keys (u64 + u32 = 16, transient), the order (4), the per-face counts ((u16, u16, u8) = 6) and the three
/// f32 outputs (12).
pub const WORK_BYTES_PER_FACE: usize = 16 + 4 + 6 + 12;

#[inline]
fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn u01(h: u64) -> f64 {
    (h >> 11) as f64 / (1u64 << 53) as f64
}

const GOLDEN_ANGLE: f64 = 2.399_963_229_728_653; // pi * (3 - sqrt(5))

/// Rotate by the unit quaternion (w, x, y, z).
fn qrot(q: [f64; 4], v: V3) -> V3 {
    let (w, u) = (q[0], [q[1], q[2], q[3]]);
    let t = scale(cross(u, v), 2.0);
    add(add(v, scale(t, w)), cross(u, t))
}

fn ortho_frame(n: V3) -> (V3, V3) {
    let a = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let t = normalize(cross(n, a));
    (t, cross(n, t))
}

fn check_dir(v: V3, what: &str) -> crate::Result<V3> {
    let l = norm(v);
    if !v.iter().all(|x| x.is_finite()) || l.is_nan() || l <= 1e-12 {
        return Err(crate::Error::Invalid(format!("{what} {v:?} is not a usable direction (zero or non-finite)")));
    }
    Ok(scale(v, 1.0 / l))
}

/// The view directions D and the normaliser H of `p` (validated).
pub fn view_directions(p: &VisParams) -> crate::Result<(Vec<V3>, usize)> {
    let inv = |s: String| Err(crate::Error::Invalid(s));
    if let Some(e) = p.eps {
        if !(e.is_finite() && e > 0.0) {
            return inv(format!("eps {e} must be a finite number > 0"));
        }
    }
    if let Some(z) = p.ground_z {
        if !z.is_finite() {
            return inv(format!("ground_z {z} must be finite"));
        }
    }
    if !(p.ground_tol.is_finite() && p.ground_tol >= 0.0) {
        return inv(format!("ground_tol {} must be a finite number >= 0", p.ground_tol));
    }
    let h0 = splitmix(p.seed ^ 0x5649_5331); // "VIS1"
    let (h1, h2, h3) = (splitmix(h0 ^ 1), splitmix(h0 ^ 2), splitmix(h0 ^ 3));
    match &p.views {
        ViewSet::Sphere => {
            if p.dirs < 2 || !p.dirs.is_multiple_of(2) || p.dirs > MAX_DIRS {
                return inv(format!("dirs {}: the full sphere needs an even number of directions in 2..={MAX_DIRS} (antipodal pairs)", p.dirs));
            }
            // Shoemake's uniform random rotation from three hashed uniforms
            let (a, b, c) = (u01(h1), u01(h2) * std::f64::consts::TAU, u01(h3) * std::f64::consts::TAU);
            let q = [(1.0 - a).sqrt() * b.sin(), (1.0 - a).sqrt() * b.cos(), a.sqrt() * c.sin(), a.sqrt() * c.cos()];
            let k = p.dirs / 2;
            let mut d = Vec::with_capacity(p.dirs);
            for i in 0..k {
                let z = (i as f64 + 0.5) / k as f64;
                let r = (1.0 - z * z).max(0.0).sqrt();
                let ph = i as f64 * GOLDEN_ANGLE;
                d.push(qrot(q, [r * ph.cos(), r * ph.sin(), z]));
            }
            for i in 0..k {
                d.push(scale(d[i], -1.0));
            }
            Ok((d, k))
        }
        ViewSet::Cone { axis, half_angle_deg } => {
            let ax = check_dir(*axis, "cone axis")?;
            if !(half_angle_deg.is_finite() && *half_angle_deg > 0.0 && *half_angle_deg <= 180.0) {
                return inv(format!("cone half angle {half_angle_deg} must be in (0, 180] degrees"));
            }
            if p.dirs == 0 || p.dirs > MAX_DIRS {
                return inv(format!("dirs {}: must be in 1..={MAX_DIRS}", p.dirs));
            }
            let c = half_angle_deg.to_radians().cos();
            let (t, b) = ortho_frame(ax);
            let spin = u01(h1) * std::f64::consts::TAU;
            let n = p.dirs;
            let d: Vec<V3> = (0..n)
                .map(|i| {
                    let z = 1.0 - (i as f64 + 0.5) / n as f64 * (1.0 - c);
                    let r = (1.0 - z * z).max(0.0).sqrt();
                    let ph = i as f64 * GOLDEN_ANGLE + spin;
                    add(add(scale(t, r * ph.cos()), scale(b, r * ph.sin())), scale(ax, z))
                })
                .collect();
            let h = d.iter().filter(|v| dot(**v, ax) > 0.0).count();
            if h == 0 {
                return inv("cone: no view direction lies on the axis side (increase dirs)".into());
            }
            Ok((d, h))
        }
        ViewSet::Views { dirs } => {
            if dirs.is_empty() || dirs.len() > MAX_DIRS {
                return inv(format!("views: {} directions given, need 1..={MAX_DIRS}", dirs.len()));
            }
            let d: Vec<V3> = dirs.iter().enumerate().map(|(i, v)| check_dir(*v, &format!("view {i}"))).collect::<crate::Result<_>>()?;
            let h = d.len();
            Ok((d, h))
        }
    }
}

/// Err (Invalid, "vertex i [..] is not finite") when a vertex has a NaN or infinite coordinate.
pub fn check_finite(m: &TriMesh) -> crate::Result<()> {
    match m.positions.iter().position(|q| !q.iter().all(|x| x.is_finite())) {
        Some(i) => Err(crate::Error::Invalid(format!("vertex {i} {:?} is not finite", m.positions[i]))),
        None => Ok(()),
    }
}

/// Per-face visibility of `m` (see the module docs for the exact definition). Errors: non-finite vertices
/// ([`check_finite`]), a face referencing a missing vertex, bad parameters ([`view_directions`]).
pub fn face_visibility(m: &TriMesh, p: &VisParams) -> crate::Result<Visibility> {
    face_visibility_of(m, p, None)
}

/// FYM-GM4c: (seen outer views, seen inner views) of the listed faces only, in the order given, against the WHOLE
/// mesh: exactly the counts [`face_visibility`] computes for them (the same code; a degenerate or ground face counts
/// (0, 0)). For a few faces of a big mesh (debris pieces of a 5 M-face body) this casts only their rays.
pub fn faces_seen_counts(m: &TriMesh, p: &VisParams, faces: &[u32]) -> crate::Result<Vec<(u16, u16)>> {
    let mut out = Vec::new();
    face_visibility_of(m, p, Some((faces, &mut out)))?;
    Ok(out)
}

/// FYM-GM4c: the faces to test and where their (outer, inner) seen counts go; `None` = every face, into the result.
type SubsetOut<'a> = Option<(&'a [u32], &'a mut Vec<(u16, u16)>)>;

fn face_visibility_of(m: &TriMesh, p: &VisParams, subset: SubsetOut<'_>) -> crate::Result<Visibility> {
    let (dirs, h) = view_directions(p)?;
    let (pos, tris) = (&m.positions, &m.triangles);
    let nf = tris.len();
    check_finite(m)?;
    if tris.iter().any(|t| t.iter().any(|&v| v as usize >= pos.len())) {
        return Err(crate::Error::Invalid("a face references a missing vertex".into()));
    }
    // bounding box of the faces' vertices (f64): the centre recentres the ray test, the diagonal scales eps / slack
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for t in tris {
        for &v in t {
            let q = pos[v as usize];
            for k in 0..3 {
                lo[k] = lo[k].min(q[k]);
                hi[k] = hi[k].max(q[k]);
            }
        }
    }
    let (centre, diag) = if nf > 0 { (scale(add(lo, hi), 0.5), norm(sub(hi, lo))) } else { ([0.0; 3], 0.0) };
    if !(diag.is_finite() && centre.iter().all(|x| x.is_finite())) {
        // finite coordinates near f64::MAX overflow the extent (inf eps / slack, NaN ray origins): refuse, do not guess
        return Err(crate::Error::Invalid("the bounding box of the faces overflows f64 (coordinates too large)".into()));
    }
    let (eps, eps_relative) = match p.eps {
        Some(e) => (e, false),
        None => (EPS_REL * diag, true),
    };
    let slack = RAY_SLACK_REL * diag;
    let ground = |t: &[u32; 3]| match p.ground_z {
        Some(z) => t.iter().all(|&v| (pos[v as usize][2] - z).abs() <= p.ground_tol),
        None => false,
    };
    let min_area = degen_area(pos);
    let bvh = Bvh::from_parts(pos.iter().map(|q| sub(*q, centre)).collect(), tris.to_vec());
    let rpos = bvh.positions();
    let order = match &subset {
        Some((faces, _)) => {
            if let Some(&f) = faces.iter().find(|&&f| f as usize >= nf) {
                return Err(crate::Error::Invalid(format!("face {f} is not in the mesh ({nf} faces)")));
            }
            faces.to_vec()
        }
        None => morton_order(nf, &|f| face_nc(rpos, tris[f], 0.0).1),
    };
    // per face: (seen outer, seen inner, flags: 1 = degenerate, 2 = ground)
    let counts: Vec<(u16, u16, u8)> = order
        .par_iter()
        .map(|&f| {
            let t = tris[f as usize];
            // normal and degeneracy as `hidden_share` sees them (input positions), centroid in the recentred frame
            let (n, _, dg) = face_nc(pos, t, min_area);
            if dg {
                return (0, 0, 1);
            }
            if ground(&t) {
                return (0, 0, 2);
            }
            let c = face_nc(rpos, t, 0.0).1;
            let (oo, oi) = (add(c, scale(n, eps)), sub(c, scale(n, eps)));
            let (mut so, mut si) = (0u16, 0u16);
            for v in &dirs {
                let s = dot(*v, n);
                if s > 0.0 {
                    if !bvh.occluded_world_slack(oo, *v, 0.0, f64::INFINITY, slack) {
                        so += 1;
                    }
                } else if s < 0.0 && !bvh.occluded_world_slack(oi, *v, 0.0, f64::INFINITY, slack) {
                    si += 1;
                }
            }
            (so, si, 0)
        })
        .collect();
    drop(bvh);
    if let Some((_, out)) = subset {
        out.extend(counts.iter().map(|c| (c.0, c.1)));
        return Ok(Visibility::default());
    }
    let mut vis = Visibility {
        score: vec![0.0; nf],
        outer: vec![0.0; nf],
        inner: vec![0.0; nf],
        directions: dirs.len(),
        views_per_side_max: h,
        eps,
        eps_relative,
        ray_slack: slack,
        ..Default::default()
    };
    let hf = h as f64;
    for (i, &f) in order.iter().enumerate() {
        let f = f as usize;
        let (so, si, fl) = counts[i];
        match fl {
            1 => vis.degenerate_faces += 1,
            2 => vis.ground_faces += 1,
            _ => {}
        }
        vis.outer[f] = (so as f64 / hf).min(1.0) as f32;
        vis.inner[f] = (si as f64 / hf).min(1.0) as f32;
        vis.score[f] = ((so as f64 + si as f64) / hf).min(1.0) as f32;
    }
    Ok(vis)
}

/// `p` as JSON with `eps` replaced by the value `v` used and `eps_relative` added (the CLI's and Python's `params`).
pub fn params_json(p: &VisParams, v: &Visibility) -> serde_json::Value {
    let mut j = serde_json::to_value(p).unwrap_or_default();
    if let Some(o) = j.as_object_mut() {
        o.insert("eps".into(), serde_json::json!(v.eps));
        o.insert("eps_relative".into(), serde_json::json!(v.eps_relative));
    }
    j
}

// ------------------------------------------------------------------------------------------------ report

/// Thresholds of the hidden-share report: `0` means "never seen" (score == 0), any other t means score < t.
pub const HIDDEN_THRESHOLDS: [f64; 3] = [0.0, 0.05, 0.25];

#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct ShareRow {
    /// "score == 0" (never seen) or "score < t"
    pub rule: String,
    pub threshold: f64,
    pub faces: usize,
    pub area: f64,
    /// faces / counted faces
    pub count_share: f64,
    /// area / total area of the counted faces
    pub area_share: f64,
}

#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct ComponentRow {
    /// rank by face count (0 = largest; ties: smallest first face)
    pub id: usize,
    pub faces: usize,
    pub area: f64,
    /// one area per threshold of [`HIDDEN_THRESHOLDS`]
    pub hidden_area: Vec<f64>,
    pub hidden_faces: Vec<usize>,
    /// area of faces seen only from their inner side (inner > 0, outer == 0)
    pub inner_only_area: f64,
    /// sum(area * score) / area
    pub mean_score: f64,
    /// every face never seen
    pub fully_hidden: bool,
}

#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct HiddenShare {
    /// counted faces = all faces minus degenerate ones (ground faces count, with score 0)
    pub faces: usize,
    pub degenerate_faces: usize,
    pub ground_faces: usize,
    pub total_area: f64,
    pub hidden: Vec<ShareRow>,
    /// faces seen only from their inner side (inner > 0 and outer == 0): an inverted or inner skin
    pub inner_only: ShareRow,
    /// area-weighted mean score
    pub mean_score: f64,
    /// edge-connected components of the counted faces (vertices as given: weld first)
    pub components: usize,
    pub components_fully_hidden: usize,
    pub fully_hidden_area: f64,
    /// the largest components (up to the limit passed to [`hidden_share`])
    pub component_rows: Vec<ComponentRow>,
}

fn share(rule: String, threshold: f64, faces: usize, area: f64, nf: usize, total: f64) -> ShareRow {
    let q = |a: f64, b: f64| if b > 0.0 { a / b } else { 0.0 };
    ShareRow { rule, threshold, faces, area, count_share: q(faces as f64, nf as f64), area_share: q(area, total) }
}

#[inline]
fn is_hidden(score: f32, t: f64) -> bool {
    if t == 0.0 {
        score == 0.0
    } else {
        (score as f64) < t
    }
}

/// The hidden-share report of `m` for `v` (from [`face_visibility`] on the same mesh); per-component rows for the
/// `max_component_rows` largest edge-connected components. Sums run in face order (deterministic).
pub fn hidden_share(m: &TriMesh, v: &Visibility, max_component_rows: usize) -> HiddenShare {
    let (pos, tris) = (&m.positions, &m.triangles);
    let nf = tris.len();
    assert_eq!(v.score.len(), nf, "visibility of another mesh");
    let area: Vec<f64> = tris.iter().map(|t| 0.5 * norm(tri_normal_raw(pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]))).collect();
    let min_area = degen_area(pos);
    let degen: Vec<bool> = tris.iter().map(|t| face_nc(pos, *t, min_area).2).collect();
    let et = EdgeTable::build_masked(tris, |f| !degen[f]);
    let (lab, sizes) = edges::face_components(tris, &et, |f| !degen[f]);
    drop(et);
    let nt = HIDDEN_THRESHOLDS.len();
    let mut rows: Vec<ComponentRow> = sizes
        .iter()
        .enumerate()
        .map(|(id, &faces)| ComponentRow { id, faces, hidden_area: vec![0.0; nt], hidden_faces: vec![0; nt], ..Default::default() })
        .collect();
    let mut comp_score = vec![0.0f64; sizes.len()];
    let (mut faces, mut total, mut wsum) = (0usize, 0.0f64, 0.0f64);
    let mut hid = vec![(0usize, 0.0f64); nt];
    let mut inner_only = (0usize, 0.0f64);
    for f in 0..nf {
        if degen[f] {
            continue;
        }
        let (a, s) = (area[f], v.score[f]);
        let r = &mut rows[lab[f] as usize];
        faces += 1;
        total += a;
        wsum += a * s as f64;
        r.area += a;
        comp_score[lab[f] as usize] += a * s as f64;
        for (k, &t) in HIDDEN_THRESHOLDS.iter().enumerate() {
            if is_hidden(s, t) {
                hid[k].0 += 1;
                hid[k].1 += a;
                r.hidden_faces[k] += 1;
                r.hidden_area[k] += a;
            }
        }
        if v.inner[f] > 0.0 && v.outer[f] == 0.0 {
            inner_only.0 += 1;
            inner_only.1 += a;
            r.inner_only_area += a;
        }
    }
    let (mut cfh, mut fha) = (0usize, 0.0f64);
    for (r, cs) in rows.iter_mut().zip(&comp_score) {
        r.mean_score = if r.area > 0.0 { cs / r.area } else { 0.0 };
        r.fully_hidden = r.hidden_faces[0] == r.faces;
        if r.fully_hidden {
            cfh += 1;
            fha += r.area;
        }
    }
    rows.truncate(max_component_rows);
    HiddenShare {
        faces,
        degenerate_faces: v.degenerate_faces,
        ground_faces: v.ground_faces,
        total_area: total,
        hidden: HIDDEN_THRESHOLDS
            .iter()
            .zip(&hid)
            .map(|(&t, &(n, a))| share(if t == 0.0 { "score == 0".into() } else { format!("score < {t}") }, t, n, a, faces, total))
            .collect(),
        inner_only: share("inner > 0 && outer == 0".into(), 0.0, inner_only.0, inner_only.1, faces, total),
        mean_score: if total > 0.0 { wsum / total } else { 0.0 },
        components: sizes.len(),
        components_fully_hidden: cfh,
        fully_hidden_area: fha,
        component_rows: rows,
    }
}

// ------------------------------------------------------------------------------------------------ helpers

/// Weld the vertex positions (`tol > 0`: within tol; `tol <= 0`: exact duplicates) and remap the faces WITHOUT
/// dropping any (unlike [`TriMesh::weld`]): face i of the result is face i of `m`, so per-face scores keep the
/// input's face order. Faces that collapse become degenerate (score 0, not counted).
pub fn weld_keep_faces(m: &TriMesh, tol: f64) -> TriMesh {
    let mut p = TriMesh::new(m.positions.clone(), Vec::new());
    let remap = p.weld(if tol > 0.0 { tol } else { 0.0 });
    let tris = m.triangles.iter().map(|t| t.map(|v| remap[v as usize])).collect();
    TriMesh::new(p.positions, tris)
}

/// Per-vertex score: the mean score of the non-degenerate faces using the vertex (0 for unused vertices).
pub fn vertex_scores(m: &TriMesh, v: &Visibility) -> Vec<f32> {
    let mut s = vec![0.0f64; m.n_verts()];
    let mut c = vec![0u32; m.n_verts()];
    let min_area = degen_area(&m.positions);
    for (f, t) in m.triangles.iter().enumerate() {
        if face_nc(&m.positions, *t, min_area).2 {
            continue;
        }
        for &x in t {
            s[x as usize] += v.score[f] as f64;
            c[x as usize] += 1;
        }
    }
    s.iter().zip(&c).map(|(&a, &n)| if n > 0 { (a / n as f64) as f32 } else { 0.0 }).collect()
}

/// Colour ramp: score 0 = red (1,0,0), 1 = green (0,1,0), linear in between (linear-light RGB).
pub fn ramp(s: f32) -> [f32; 3] {
    let s = s.clamp(0.0, 1.0);
    [1.0 - s, s, 0.0]
}

/// Binary glTF of `m` with the per-vertex score as COLOR_0 (VEC3 float, [`ramp`]) and as the custom float attribute
/// `_VISIBILITY` ([`vertex_scores`]); POSITION f32 + u32 indices as in [`crate::io::save_glb`].
pub fn save_visibility_glb(path: &std::path::Path, m: &TriMesh, v: &Visibility) -> crate::Result<()> {
    use std::io::Write;
    let vs = vertex_scores(m, v);
    let (nv, nf) = (m.n_verts(), m.n_faces());
    let mut bin: Vec<u8> = Vec::with_capacity(nv * 28 + nf * 12);
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for p in &m.positions {
        for k in 0..3 {
            let x = p[k] as f32;
            lo[k] = lo[k].min(x);
            hi[k] = hi[k].max(x);
            bin.extend_from_slice(&x.to_le_bytes());
        }
    }
    if nv == 0 {
        (lo, hi) = ([0.0; 3], [0.0; 3]);
    }
    let pos_len = bin.len();
    for &s in &vs {
        for c in ramp(s) {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let col_len = bin.len() - pos_len;
    for &s in &vs {
        bin.extend_from_slice(&s.to_le_bytes());
    }
    let vis_len = bin.len() - pos_len - col_len;
    for t in &m.triangles {
        for &x in t {
            bin.extend_from_slice(&x.to_le_bytes());
        }
    }
    let idx_len = bin.len() - pos_len - col_len - vis_len;
    let (smin, smax) = vs.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &s| (a.min(s), b.max(s)));
    let (smin, smax) = if nv == 0 { (0.0, 0.0) } else { (smin, smax) };
    let json = serde_json::json!({
        "asset": {"version": "2.0", "generator": format!("fymesher {} visibility", env!("CARGO_PKG_VERSION"))},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "fymesher_visibility"}],
        "meshes": [{"name": "fymesher_visibility", "primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 1, "_VISIBILITY": 2},
            "indices": 3, "mode": 4}]}],
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": pos_len, "target": 34962},
            {"buffer": 0, "byteOffset": pos_len, "byteLength": col_len, "target": 34962},
            {"buffer": 0, "byteOffset": pos_len + col_len, "byteLength": vis_len, "target": 34962},
            {"buffer": 0, "byteOffset": pos_len + col_len + vis_len, "byteLength": idx_len, "target": 34963}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": nv, "type": "VEC3", "min": lo, "max": hi},
            {"bufferView": 1, "componentType": 5126, "count": nv, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": nv, "type": "SCALAR", "min": [smin], "max": [smax]},
            {"bufferView": 3, "componentType": 5125, "count": nf * 3, "type": "SCALAR"}
        ]
    });
    let mut js = serde_json::to_vec(&json)?;
    while !js.len().is_multiple_of(4) {
        js.push(b' ');
    }
    let total = 12 + 8 + js.len() + 8 + bin.len();
    crate::io::check_output_file("output file", path)?;
    crate::io::atomic_write(path, |f| {
        let mut w = std::io::BufWriter::new(f);
        w.write_all(b"glTF")?;
        w.write_all(&2u32.to_le_bytes())?;
        w.write_all(&(total as u32).to_le_bytes())?;
        w.write_all(&(js.len() as u32).to_le_bytes())?;
        w.write_all(b"JSON")?;
        w.write_all(&js)?;
        w.write_all(&(bin.len() as u32).to_le_bytes())?;
        w.write_all(b"BIN\0")?;
        w.write_all(&bin)?;
        w.flush()
    })?;
    Ok(())
}

/// FNV-1a 64 of a byte stream (the `--scores` file names its input by this hash).
pub fn fnv1a64(r: &mut impl std::io::Read) -> std::io::Result<u64> {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = r.read(&mut buf)?;
        if n == 0 {
            return Ok(h);
        }
        for &b in &buf[..n] {
            h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sphere_set_is_antipodal_and_unit() {
        let (d, h) = view_directions(&VisParams::default()).unwrap();
        assert_eq!((d.len(), h), (64, 32));
        for i in 0..32 {
            assert!((norm(d[i]) - 1.0).abs() < 1e-12);
            assert_eq!(d[i + 32], scale(d[i], -1.0));
        }
        // every generic hemisphere holds exactly H views
        for n in [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], normalize([0.3, -0.7, 0.2])] {
            assert_eq!(d.iter().filter(|v| dot(**v, n) > 0.0).count(), 32);
        }
    }

    #[test]
    fn cone_set_stays_in_the_cone() {
        let p = VisParams { views: ViewSet::Cone { axis: [0.0, 0.0, 2.0], half_angle_deg: 30.0 }, dirs: 50, ..Default::default() };
        let (d, h) = view_directions(&p).unwrap();
        assert_eq!((d.len(), h), (50, 50));
        assert!(d.iter().all(|v| v[2] >= 30f64.to_radians().cos() - 1e-12));
    }

    #[test]
    fn overflowing_bounding_box_is_an_error_not_nan_rays() {
        // finite coordinates whose box diagonal overflows f64 would make eps and the ray slack infinite
        let m = TriMesh::new(vec![[-1e308, 0.0, 0.0], [1e308, 0.0, 0.0], [0.0, 1e308, 0.0]], vec![[0, 1, 2]]);
        for eps in [None, Some(1.0)] {
            let p = VisParams { eps, ..Default::default() };
            assert!(face_visibility(&m, &p).is_err(), "eps {eps:?}");
        }
    }

    #[test]
    fn bad_params_are_errors() {
        for p in [
            VisParams { dirs: 63, ..Default::default() },
            VisParams { dirs: 0, ..Default::default() },
            VisParams { eps: Some(0.0), ..Default::default() },
            VisParams { ground_z: Some(f64::NAN), ..Default::default() },
            VisParams { views: ViewSet::Cone { axis: [0.0; 3], half_angle_deg: 30.0 }, ..Default::default() },
            VisParams { views: ViewSet::Cone { axis: [0.0, 0.0, 1.0], half_angle_deg: 0.0 }, ..Default::default() },
            VisParams { views: ViewSet::Views { dirs: vec![] }, ..Default::default() },
            VisParams { views: ViewSet::Views { dirs: vec![[f64::INFINITY, 0.0, 0.0]] }, ..Default::default() },
        ] {
            assert!(view_directions(&p).is_err(), "{p:?}");
        }
    }
}
