//! Low-mesh preparation, MikkTSpace tangent frames, angle-weighted watertight cage normals, and per-vertex BVH cage
//! offset survey for [`crate::bake`].

use std::collections::HashMap;

use rayon::prelude::*;

use crate::attrs::WedgeAttrs;
use crate::bake::material::HighScene;
use crate::bake::{CageMode, CageReport};
use crate::math::*;
use crate::mesh::TriMesh;
use crate::uv::{unwrap, UvParams};
use crate::{Error, Result};

/// Prepared low-poly target mesh with `V-up` baking UVs, MikkTSpace tangents, and per-vertex cage vectors.
pub struct LowScene {
    pub mesh: TriMesh,
    pub bbox_diag: f64,
    /// Per-corner baking UVs (`3 * n_faces`) in `[0, 1]^2` (`V-up`, `(0,0)` = bottom-left, matching OpenGL / Blender).
    pub corner_uvs: Vec<[f32; 2]>,
    /// Per-corner shading normals (`3 * n_faces`, unit).
    pub corner_normals: Vec<[f32; 3]>,
    /// Per-corner MikkTSpace tangents `[Tx, Ty, Tz, sign]` (`3 * n_faces`) computed on `(mesh, corner_normals, corner_uvs)`.
    pub corner_tangents: Vec<[f32; 4]>,
    /// Per-vertex watertight angle-weighted cage extrusion direction (`mesh.n_verts()`).
    pub vert_cage_dir: Vec<V3>,
    /// Per-vertex cage outward extrusion distance in mesh units (`mesh.n_verts()`).
    pub vert_cage_offset: Vec<f64>,
    /// Maximum inward travel past `P_low` (`t_max = d_cage + inward_reach`) in mesh units.
    pub inward_reach: f64,
    /// Maximum closest-point fallback radius in mesh units.
    pub max_fallback_dist: f64,
    /// Approximate world-space footprint of one texel (`sqrt(surface_area / (uv_area * size^2))`).
    pub texel_world_size: f64,
    /// Optional per-face part group id for `--match-by-name` (empty in single-part bakes).
    pub face_part: Vec<u32>,
    /// Summary recorded in `bake_report.json`.
    pub cage_report: CageReport,
    /// Whether `uv0` was automatically generated via `fymesher_core::uv::unwrap`.
    pub auto_unwrapped: bool,
}

/// Angle at vertex `a` of triangle `(a, b, c)`.
#[inline]
fn corner_angle(a: V3, b: V3, c: V3) -> f64 {
    let e1 = sub(b, a);
    let e2 = sub(c, a);
    let l1 = norm(e1);
    let l2 = norm(e2);
    if l1 <= 1e-300 || l2 <= 1e-300 {
        return 0.0;
    }
    let cos_a = (dot(e1, e2) / (l1 * l2)).clamp(-1.0, 1.0);
    cos_a.acos()
}

/// Build angle-weighted welded vertex normals and the vertex-to-weld-group mapping so hard edges and UV-seam split
/// vertices share an identical, diagonal-unbiased cage extrusion vector.
fn build_welded_cage_normals(mesh: &TriMesh, bbox_min: V3, bbox_diag: f64) -> (Vec<usize>, usize, Vec<V3>) {
    let cell = (1e-6 * bbox_diag).max(1e-12);
    let inv_cell = 1.0 / cell;
    let mut map: HashMap<[i64; 3], usize> = HashMap::with_capacity(mesh.n_verts());
    let mut vert_to_weld = Vec::with_capacity(mesh.n_verts());
    for p in &mesh.positions {
        let key = [
            ((p[0] - bbox_min[0]) * inv_cell).round() as i64,
            ((p[1] - bbox_min[1]) * inv_cell).round() as i64,
            ((p[2] - bbox_min[2]) * inv_cell).round() as i64,
        ];
        let next_id = map.len();
        let wid = *map.entry(key).or_insert(next_id);
        vert_to_weld.push(wid);
    }
    let n_weld = map.len();
    let mut weld_acc = vec![[0.0f64; 3]; n_weld];
    for f in 0..mesh.n_faces() {
        let t = mesh.triangles[f];
        let (a, b, c) = (
            mesh.positions[t[0] as usize],
            mesh.positions[t[1] as usize],
            mesh.positions[t[2] as usize],
        );
        let raw = tri_normal_raw(a, b, c);
        let rl = norm(raw);
        if rl <= 1e-300 || !rl.is_finite() {
            continue;
        }
        let fn_unit = scale(raw, 1.0 / rl);
        let angles = [corner_angle(a, b, c), corner_angle(b, c, a), corner_angle(c, a, b)];
        for k in 0..3 {
            let wid = vert_to_weld[t[k] as usize];
            let w_n = scale(fn_unit, angles[k]);
            weld_acc[wid] = add(weld_acc[wid], w_n);
        }
    }
    let mut weld_dir = vec![[0.0, 0.0, 1.0]; n_weld];
    for (wid, acc) in weld_acc.into_iter().enumerate() {
        let l = norm(acc);
        if l > 1e-20 && l.is_finite() {
            weld_dir[wid] = scale(acc, 1.0 / l);
        }
    }
    let vert_dirs = vert_to_weld.iter().map(|&wid| weld_dir[wid]).collect();
    (vert_to_weld, n_weld, vert_dirs)
}

#[allow(clippy::too_many_arguments)]
impl LowScene {
    pub fn build(
        mesh: TriMesh,
        attrs: Option<&WedgeAttrs>,
        input_uv_v_up: bool,
        auto_unwrap: bool,
        allow_udim: bool,
        size: u32,
        margin_px: u32,
        cage_mode: CageMode,
        max_distance: Option<f64>,
        backface_cos: f64,
        high: &HighScene,
    ) -> Result<(Self, Vec<String>)> {
        crate::io::validate(&mesh)?;
        if mesh.n_faces() == 0 {
            return Err(Error::Invalid("bake: low mesh has 0 faces".into()));
        }
        let (bbox_min, bbox_max) = mesh.bbox();
        let bbox_diag = dist(bbox_min, bbox_max).max(1e-12);
        let n_faces = mesh.n_faces();
        let mut warnings = Vec::new();

        let ratio = bbox_diag / high.bbox_diag;
        if !(0.8..=1.25).contains(&ratio) {
            warnings.push(format!(
                "low / high bounding-box diagonal ratio is {ratio:.3}: the models may not share one coordinate frame"
            ));
        }

        // 1. Resolve `V-up` baking UVs (`uv0`), auto-unwrapping when requested or absent in module mode
        let (corner_uvs, auto_unwrapped) = match attrs.filter(|w| !w.uv0.is_empty()) {
            Some(w) => {
                w.validate(n_faces)?;
                let uvs: Vec<[f32; 2]> = if input_uv_v_up {
                    w.uv0.clone()
                } else {
                    w.uv0.iter().map(|u| [u[0], 1.0 - u[1]]).collect()
                };
                (uvs, false)
            }
            None if auto_unwrap => {
                let mut up = UvParams {
                    texture_size: size.clamp(16, 16384),
                    margin_px: margin_px.min(64).min(size.saturating_sub(8) / 4),
                    ..UvParams::default()
                };
                if up.validate().is_err() {
                    up = UvParams::default();
                }
                let out = unwrap(&mesh, &up)?;
                (out.uv, true)
            }
            None => {
                return Err(Error::Invalid(
                    "bake: low mesh has no UV coordinates (pass --auto-unwrap or run `fymesher uv` first)".into(),
                ));
            }
        };

        // Check UV bounds (`[0, 1]^2` for single-atlas bakes; UDIM `u >= 0, v >= 0` when `allow_udim` is true)
        let (mut u_min, mut u_max) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut v_min, mut v_max) = (f32::INFINITY, f32::NEG_INFINITY);
        for uv in &corner_uvs {
            if !uv[0].is_finite() || !uv[1].is_finite() {
                return Err(Error::Invalid("bake: low mesh UVs contain NaN/inf".into()));
            }
            u_min = u_min.min(uv[0]);
            u_max = u_max.max(uv[0]);
            v_min = v_min.min(uv[1]);
            v_max = v_max.max(uv[1]);
        }
        if !allow_udim && (u_min < -1e-4 || v_min < -1e-4 || u_max > 1.0 + 1e-4 || v_max > 1.0 + 1e-4) {
            let udim_ok = u_min >= -1e-4 && v_min >= -1e-4 && u_max <= 10.0 + 1e-4 && v_max <= 10.0 + 1e-4;
            let hint = if udim_ok {
                "run `fymesher uv` on the low mesh first, or pass --udim for UDIM tiles in [0, 10]; --auto-unwrap only runs when the low mesh has no UVs"
            } else {
                "run `fymesher uv` on the low mesh first; --auto-unwrap only runs when the low mesh has no UVs"
            };
            return Err(Error::Invalid(format!(
                "bake: low mesh UVs [{u_min:.4}, {u_max:.4}] x [{v_min:.4}, {v_max:.4}] lie outside [0, 1] ({hint})"
            )));
        }
        if allow_udim && (u_min < -1e-4 || v_min < -1e-4 || u_max > 10.0 + 1e-4 || v_max > 10.0 + 1e-4) {
            return Err(Error::Invalid(format!(
                "bake: UDIM low mesh UVs [{u_min:.4}, {u_max:.4}] x [{v_min:.4}, {v_max:.4}] lie outside UDIM range [0, 10] x [0, 10] (run `fymesher uv` on the low mesh first; --auto-unwrap only runs when the low mesh has no UVs)"
            )));
        }

        // 2. Resolve per-corner shading normals: use input `WedgeAttrs::normal` when present; otherwise flat geometric
        //    face normals (matching glTF 2.0 §3.7.2.1 & `low_baked.glb` export so baked tangent normals match shading!).
        let corner_normals: Vec<[f32; 3]> = if let Some(w) = attrs.filter(|w| !w.normal.is_empty()) {
            w.normal
                .iter()
                .enumerate()
                .map(|(ci, n)| {
                    let v = [n[0] as f64, n[1] as f64, n[2] as f64];
                    let l = norm(v);
                    if l > 1e-20 {
                        [(v[0] / l) as f32, (v[1] / l) as f32, (v[2] / l) as f32]
                    } else {
                        let (a, b, c) = mesh.tri(ci / 3);
                        let raw = tri_normal_raw(a, b, c);
                        let rl = norm(raw);
                        if rl > 1e-300 {
                            [(raw[0] / rl) as f32, (raw[1] / rl) as f32, (raw[2] / rl) as f32]
                        } else {
                            [0.0, 0.0, 1.0]
                        }
                    }
                })
                .collect()
        } else {
            let mut out = Vec::with_capacity(3 * n_faces);
            for f in 0..n_faces {
                let (a, b, c) = mesh.tri(f);
                let raw = tri_normal_raw(a, b, c);
                let rl = norm(raw);
                let nf = if rl > 1e-300 {
                    [(raw[0] / rl) as f32, (raw[1] / rl) as f32, (raw[2] / rl) as f32]
                } else {
                    [0.0, 0.0, 1.0]
                };
                out.extend_from_slice(&[nf, nf, nf]);
            }
            out
        };

        // 3. Compute exact MikkTSpace per-corner tangents on the shipped triangulation with `V-up` UVs
        let pos32: Vec<[f32; 3]> = mesh
            .positions
            .iter()
            .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
            .collect();
        let corner_tangents = fymesher_mikk::compute_tri_tangents(&pos32, &mesh.triangles, &corner_normals, &corner_uvs);

        // Estimate world texel size for curvature radius
        let mut area_3d = 0.0f64;
        let mut area_uv = 0.0f64;
        for f in 0..n_faces {
            let (a, b, c) = mesh.tri(f);
            area_3d += 0.5 * norm(tri_normal_raw(a, b, c));
            let u0 = corner_uvs[3 * f];
            let u1 = corner_uvs[3 * f + 1];
            let u2 = corner_uvs[3 * f + 2];
            let du1 = [u1[0] as f64 - u0[0] as f64, u1[1] as f64 - u0[1] as f64];
            let du2 = [u2[0] as f64 - u0[0] as f64, u2[1] as f64 - u0[1] as f64];
            area_uv += 0.5 * (du1[0] * du2[1] - du1[1] * du2[0]).abs();
        }
        let texel_world_size = if area_uv > 1e-12 && area_3d > 0.0 {
            (area_3d / (area_uv * (size as f64) * (size as f64))).sqrt()
        } else {
            bbox_diag / (size as f64).max(1.0)
        };

        // 4. Build angle-weighted welded cage directions + cage offset distances
        crate::progress::stage("bake.cage");
        crate::progress::tick(0, 2);
        let (vert_to_weld, n_weld, vert_cage_dir) = build_welded_cage_normals(&mesh, bbox_min, bbox_diag);

        let (vert_cage_offset, inward_reach, max_fallback_dist, cage_report) = match cage_mode {
            CageMode::Auto => {
                let ext = 0.02 * high.bbox_diag;
                let max_ray = max_distance.unwrap_or(2.0 * ext).max(ext);
                let offsets = vec![ext; mesh.n_verts()];
                let rep = CageReport {
                    mode: "auto".into(),
                    offset_min: ext,
                    offset_p95: ext,
                    offset_max: ext,
                    max_distance: max_ray,
                    high_bbox_diagonal: high.bbox_diag,
                    low_bbox_diagonal: bbox_diag,
                };
                (offsets, max_ray - ext, max_ray, rep)
            }
            CageMode::Fixed(ext) => {
                let max_ray = max_distance.unwrap_or((2.0 * ext).max(0.02 * high.bbox_diag)).max(ext);
                let offsets = vec![ext; mesh.n_verts()];
                let rep = CageReport {
                    mode: "fixed".into(),
                    offset_min: ext,
                    offset_p95: ext,
                    offset_max: ext,
                    max_distance: max_ray,
                    high_bbox_diagonal: high.bbox_diag,
                    low_bbox_diagonal: bbox_diag,
                };
                (offsets, (max_ray - ext).max(ext), max_ray, rep)
            }
            CageMode::Survey => {
                let max_cap = max_distance.unwrap_or(0.15 * high.bbox_diag).max(1e-9);
                // FYM-BK5 study hook (FYM-BK3v open question 1): `FYMESHER_BAKE_SURVEY_FLOOR=<fraction of the high
                // diagonal>` raises the surveyed per-vertex offset floor (default 0.0005). A measurement switch, not a
                // product setting: `--cage survey` stays opt-in.
                let floor_frac = std::env::var("FYMESHER_BAKE_SURVEY_FLOOR")
                    .ok()
                    .and_then(|v| v.trim().parse::<f64>().ok())
                    .filter(|f| f.is_finite() && *f > 0.0 && *f < 0.15)
                    .unwrap_or(0.0005);
                let min_floor = (floor_frac * high.bbox_diag).min(0.5 * max_cap);
                let safety_pad = 1e-4 * high.bbox_diag;
                // Adaptive barycentric lattice per low triangle (`>= ~8k` survey rays across even 2-triangle cards)
                // so displacements peaking inside large coarse low triangles are surveyed reliably.
                let m = ((8192usize / n_faces.max(1)).isqrt()).clamp(3, 32);
                let inv_m = 1.0 / (m as f64);
                let mut bary_samples = Vec::with_capacity((m + 1) * (m + 2) / 2 + 1);
                for bi in 0..=m {
                    for bj in 0..=(m - bi) {
                        let bk = m - bi - bj;
                        bary_samples.push([bi as f64 * inv_m, bj as f64 * inv_m, bk as f64 * inv_m]);
                    }
                }
                if !m.is_multiple_of(3) {
                    bary_samples.push([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]);
                }
                let chunk = 2048usize;
                let n_chunks = n_faces.div_ceil(chunk);
                let mut face_survey = vec![(0.0f64, max_cap); n_faces];
                let ray_eps = (1e-6 * high.bbox_diag).max(1e-9);
                for ci in 0..n_chunks {
                    crate::progress::tick(ci, n_chunks);
                    let f0 = ci * chunk;
                    let f1 = (f0 + chunk).min(n_faces);
                    face_survey[f0..f1].par_iter_mut().enumerate().for_each(|(local, slot)| {
                        let f = f0 + local;
                        let t = mesh.triangles[f];
                        let (p0, p1, p2) = (
                            mesh.positions[t[0] as usize],
                            mesh.positions[t[1] as usize],
                            mesh.positions[t[2] as usize],
                        );
                        let (d0, d1, d2) = (
                            vert_cage_dir[t[0] as usize],
                            vert_cage_dir[t[1] as usize],
                            vert_cage_dir[t[2] as usize],
                        );
                        let mut need = 0.0f64;
                        let mut blocker = max_cap;
                        for b in &bary_samples {
                            let p = [
                                b[0] * p0[0] + b[1] * p1[0] + b[2] * p2[0],
                                b[0] * p0[1] + b[1] * p1[1] + b[2] * p2[1],
                                b[0] * p0[2] + b[1] * p1[2] + b[2] * p2[2],
                            ];
                            let raw_d = [
                                b[0] * d0[0] + b[1] * d1[0] + b[2] * d2[0],
                                b[0] * d0[1] + b[1] * d1[1] + b[2] * d2[1],
                                b[0] * d0[2] + b[1] * d1[2] + b[2] * d2[2],
                            ];
                            let dl = norm(raw_d);
                            if dl <= 1e-20 {
                                continue;
                            }
                            let dir = scale(raw_d, 1.0 / dl);
                            // Unfiltered outward ray stops at the first surface along `+dir`:
                            // - same-facing (`dot >= backface_cos`): local outward high relief -> updates `need`
                            //   (and checks if an opposing overhang sits further out beyond `rh.t`);
                            // - opposing (`dot < backface_cos`): adjacent fin / shroud / overhang underside -> clamps `blocker`!
                            if let Some(rh) = high.bvh.first_hit(p, dir, ray_eps, max_cap) {
                                let n_hit = high.bvh.tri_unit_normal(rh.prim);
                                if dot(n_hit, dir) >= backface_cos {
                                    need = need.max(rh.t);
                                    let t_after = rh.t + (1e-4 * high.bbox_diag).max(1e-7);
                                    if t_after < max_cap {
                                        if let Some(rh2) = high.bvh.first_hit(p, dir, t_after, max_cap) {
                                            let n2 = high.bvh.tri_unit_normal(rh2.prim);
                                            if dot(n2, dir) < backface_cos {
                                                blocker = blocker.min(0.75 * rh2.t);
                                            }
                                        }
                                    }
                                } else {
                                    blocker = blocker.min(0.75 * rh.t);
                                }
                            }
                            let search_cap = blocker.min(max_cap);
                            if let Some(ch) = high.bvh.closest_oriented(p, dir, backface_cos, search_cap * search_cap) {
                                let out_proj = dot(sub(ch.point, p), dir).max(0.0);
                                let abs_d = ch.dist2.sqrt();
                                need = need.max(out_proj.max(0.20 * abs_d));
                            }
                        }
                        *slot = (need, blocker);
                    });
                }
                crate::progress::tick(n_chunks, n_chunks);

                let mut weld_need = vec![0.0f64; n_weld];
                let mut weld_blocker = vec![max_cap; n_weld];
                for (f, &(need, blk)) in face_survey.iter().enumerate() {
                    let t = mesh.triangles[f];
                    for k in 0..3 {
                        let wid = vert_to_weld[t[k] as usize];
                        if need > weld_need[wid] {
                            weld_need[wid] = need;
                        }
                        if blk < weld_blocker[wid] {
                            weld_blocker[wid] = blk;
                        }
                    }
                }
                // One 1-ring max-propagation across welded edges so neighbour transitions never undercut a ridge
                let mut smoothed = weld_need.clone();
                for t in &mesh.triangles {
                    let (w0, w1, w2) = (
                        vert_to_weld[t[0] as usize],
                        vert_to_weld[t[1] as usize],
                        vert_to_weld[t[2] as usize],
                    );
                    let m = weld_need[w0].max(weld_need[w1]).max(weld_need[w2]);
                    smoothed[w0] = smoothed[w0].max(m);
                    smoothed[w1] = smoothed[w1].max(m);
                    smoothed[w2] = smoothed[w2].max(m);
                }
                for (wid, d) in smoothed.iter_mut().enumerate() {
                    let cap_v = weld_blocker[wid].clamp(min_floor, max_cap);
                    *d = (*d * 1.25 + safety_pad).clamp(min_floor, cap_v);
                }
                let offsets: Vec<f64> = vert_to_weld.iter().map(|&wid| smoothed[wid]).collect();
                let mut sorted = smoothed;
                sorted.sort_by(|a, b| a.total_cmp(b));
                let off_min = sorted.first().copied().unwrap_or(min_floor);
                let off_max = sorted.last().copied().unwrap_or(min_floor);
                let p95_idx = (((sorted.len().saturating_sub(1)) as f64) * 0.95).round() as usize;
                let off_p95 = sorted.get(p95_idx).copied().unwrap_or(off_max);

                let fallback_dist = max_distance
                    .unwrap_or((off_p95 * 1.5).clamp(0.005 * high.bbox_diag, 0.04 * high.bbox_diag))
                    .max(1e-9);
                let rep = CageReport {
                    mode: "survey".into(),
                    offset_min: off_min,
                    offset_p95: off_p95,
                    offset_max: off_max,
                    max_distance: max_cap,
                    high_bbox_diagonal: high.bbox_diag,
                    low_bbox_diagonal: bbox_diag,
                };
                (offsets, max_cap, fallback_dist, rep)
            }
        };
        crate::progress::tick(2, 2);

        // Check normal orientation agreement on a sparse sample of faces (matches `_blender_bake.py` warning)
        let stride = (n_faces / 512).max(1);
        let (mut matched, mut opposed) = (0usize, 0usize);
        let check_r2 = (max_fallback_dist.max(0.05 * high.bbox_diag)).powi(2);
        for f in (0..n_faces).step_by(stride) {
            let (a, b, c) = mesh.tri(f);
            let center = scale(add(add(a, b), c), 1.0 / 3.0);
            let n0 = corner_normals[3 * f];
            let nl = [n0[0] as f64, n0[1] as f64, n0[2] as f64];
            if let Some(h) = high.bvh.closest(center) {
                if h.dist2 <= check_r2 {
                    matched += 1;
                    let nh = high.bvh.tri_unit_normal(h.prim);
                    if dot(nl, nh) < 0.0 {
                        opposed += 1;
                    }
                }
            }
        }
        if matched >= 4 && (opposed * 4 > matched) {
            let pct = 100.0 * (opposed as f64) / (matched as f64);
            warnings.push(format!(
                "low and high normals oppose on {pct:.1}% of matched faces: low mesh normals may be flipped"
            ));
        }

        Ok((
            Self {
                mesh,
                bbox_diag,
                corner_uvs,
                corner_normals,
                corner_tangents,
                vert_cage_dir,
                vert_cage_offset,
                inward_reach,
                max_fallback_dist,
                texel_world_size,
                face_part: Vec::new(),
                cage_report,
                auto_unwrapped,
            },
            warnings,
        ))
    }
}
