//! Fast in-process per-face residual probe for the router (FYM-BK3 Stage S6, [`probe_residuals`]).
//!
//! Computes per-face residual energy across three layers — geometric height displacement, surface normal deviation, and
//! intra-face linear colour variance — directly on any candidate `TriMesh` (no UVs required, no images allocated or
//! written) in milliseconds to seconds.

use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::attrs::WedgeAttrs;
use crate::bake::material::HighScene;
use crate::math::*;
use crate::mesh::TriMesh;
use crate::{Error, Result};

/// Configuration for [`probe_residuals`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProbeParams {
    /// Deterministic barycentric samples per low triangle (`1`, `4`, `7`, or `16`; default `7`).
    pub samples_per_face: usize,
    /// Minimum `dot(n_high, n_low)` accepted (thin-wall backface rejection; default `-0.25`).
    pub backface_cos: f64,
    /// Maximum search distance in mesh units (`None` = `0.05 * high.bbox_diag`).
    pub max_distance: Option<f64>,
}

impl Default for ProbeParams {
    fn default() -> Self {
        Self {
            samples_per_face: 7,
            backface_cos: -0.25,
            max_distance: None,
        }
    }
}

/// Per-face residual breakdown for face `f` of the candidate low mesh (`0..low.n_faces()`).
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct FaceResidual {
    pub area: f64,
    /// RMS signed height residual `dot(P_hi - P_low, N_low)` in mesh units.
    pub height_rms: f64,
    /// Max absolute height residual `|dot(P_hi - P_low, N_low)|` in mesh units.
    pub height_max: f64,
    /// Mean normal residual energy `1 - dot(N_hi, N_low)` in `[0, 2]`.
    pub normal_energy: f64,
    /// Mean normal angular deviation in degrees.
    pub normal_mean_deg: f64,
    /// Intra-face scene-linear RGB variance `E[||C_hi - mean_f(C_hi)||^2]` (albedo detail moved into texture map).
    pub color_energy: f64,
    /// Fraction of face samples that missed the high surface within `max_distance` (`[0, 1]`).
    pub miss_share: f64,
}

/// Aggregate + per-face residual report returned by [`probe_residuals`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ResidualProbeReport {
    pub high_faces: usize,
    pub low_faces: usize,
    pub samples_per_face: usize,
    pub high_bbox_diagonal: f64,
    /// Area-weighted RMS height residual normalised by `high_bbox_diagonal`.
    pub height_rms_rel: f64,
    /// P95 per-face height RMS normalised by `high_bbox_diagonal`.
    pub height_p95_rel: f64,
    /// Area-weighted mean normal energy `E_A[1 - cos(theta)]`.
    pub normal_energy_mean: f64,
    /// Area-weighted mean normal deviation in degrees.
    pub normal_deg_mean: f64,
    /// Area-weighted mean intra-face linear RGB colour variance.
    pub color_energy_mean: f64,
    /// Area-weighted missed sample share.
    pub miss_share_mean: f64,
    /// Combined dimensionless bake-unrecoverable distortion score (`height_rms_rel + 0.15 * normal_energy_mean + 0.5 * miss_share_mean`)
    /// for ranking candidate low meshes before baking.
    pub composite_residual: f64,
    pub probe_seconds: f64,
    pub per_face: Vec<FaceResidual>,
}

fn bary_rule(k: usize) -> &'static [[f64; 3]] {
    static B1: [[f64; 3]; 1] = [[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]];
    static B4: [[f64; 3]; 4] = [
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        [0.6, 0.2, 0.2],
        [0.2, 0.6, 0.2],
        [0.2, 0.2, 0.6],
    ];
    static B7: [[f64; 3]; 7] = [
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        [0.70, 0.15, 0.15],
        [0.15, 0.70, 0.15],
        [0.15, 0.15, 0.70],
        [0.10, 0.45, 0.45],
        [0.45, 0.10, 0.45],
        [0.45, 0.45, 0.10],
    ];
    static B16: [[f64; 3]; 16] = [
        [1.0 / 12.0, 1.0 / 12.0, 10.0 / 12.0],
        [1.0 / 12.0, 4.0 / 12.0, 7.0 / 12.0],
        [1.0 / 12.0, 7.0 / 12.0, 4.0 / 12.0],
        [1.0 / 12.0, 10.0 / 12.0, 1.0 / 12.0],
        [2.0 / 12.0, 2.0 / 12.0, 8.0 / 12.0],
        [2.0 / 12.0, 5.0 / 12.0, 5.0 / 12.0],
        [2.0 / 12.0, 8.0 / 12.0, 2.0 / 12.0],
        [4.0 / 12.0, 1.0 / 12.0, 7.0 / 12.0],
        [4.0 / 12.0, 4.0 / 12.0, 4.0 / 12.0],
        [4.0 / 12.0, 7.0 / 12.0, 1.0 / 12.0],
        [5.0 / 12.0, 2.0 / 12.0, 5.0 / 12.0],
        [5.0 / 12.0, 5.0 / 12.0, 2.0 / 12.0],
        [7.0 / 12.0, 1.0 / 12.0, 4.0 / 12.0],
        [7.0 / 12.0, 4.0 / 12.0, 1.0 / 12.0],
        [8.0 / 12.0, 2.0 / 12.0, 2.0 / 12.0],
        [10.0 / 12.0, 1.0 / 12.0, 1.0 / 12.0],
    ];
    match k {
        0 | 1 => &B1,
        2..=4 => &B4,
        5..=11 => &B7,
        _ => &B16,
    }
}

/// Probe per-face geometric height, normal, and colour residual energy against an already-built [`HighScene`],
/// allowing the router to evaluate many candidate low meshes against one cached high BVH in milliseconds.
pub fn probe_residuals_on_scene(
    high: &HighScene,
    low: &TriMesh,
    params: &ProbeParams,
) -> Result<ResidualProbeReport> {
    crate::io::validate(low)?;
    if low.n_faces() == 0 {
        return Err(Error::Invalid("probe_residuals: low mesh has 0 faces".into()));
    }
    let t0 = Instant::now();
    let rule = bary_rule(params.samples_per_face);
    let k_len = rule.len();
    let max_d = params.max_distance.unwrap_or(0.05 * high.bbox_diag).max(1e-8);
    let max_d2 = max_d * max_d;
    let bf_cos = params.backface_cos;

    let n_low = low.n_faces();
    let chunk = 4096usize;
    let n_chunks = n_low.div_ceil(chunk);
    let mut per_face = vec![FaceResidual::default(); n_low];

    for ci in 0..n_chunks {
        crate::progress::tick(ci, n_chunks);
        let f0 = ci * chunk;
        let f1 = (f0 + chunk).min(n_low);
        per_face[f0..f1].par_iter_mut().enumerate().for_each(|(loc, slot)| {
            let f = f0 + loc;
            let (a, b, c) = low.tri(f);
            let raw_n = tri_normal_raw(a, b, c);
            let dbl_area = norm(raw_n);
            let area = 0.5 * dbl_area;
            if dbl_area <= 1e-300 || !dbl_area.is_finite() {
                *slot = FaceResidual { area: 0.0, miss_share: 1.0, ..Default::default() };
                return;
            }
            let n_low_u = scale(raw_n, 1.0 / dbl_area);

            let mut h2_sum = 0.0f64;
            let mut h_max = 0.0f64;
            let mut ne_sum = 0.0f64;
            let mut deg_sum = 0.0f64;
            let mut hits = 0usize;
            let mut colors = [[0.0f64; 3]; 16];

            for b_w in rule {
                let p = [
                    b_w[0] * a[0] + b_w[1] * b[0] + b_w[2] * c[0],
                    b_w[0] * a[1] + b_w[1] * b[1] + b_w[2] * c[1],
                    b_w[0] * a[2] + b_w[1] * b[2] + b_w[2] * c[2],
                ];
                // Cast bi-directional ray along +/- n_low_u from `p + max_d * n_low_u` inward, with oriented closest fallback
                let ray_o = add(p, scale(n_low_u, max_d));
                let ray_d = neg(n_low_u);
                let resolved = if let Some((rh, bary)) =
                    high.bvh.first_hit_oriented(ray_o, ray_d, 0.0, 2.0 * max_d, n_low_u, bf_cos)
                {
                    Some((rh.prim, bary, add(ray_o, scale(ray_d, rh.t))))
                } else {
                    high.bvh
                        .closest_oriented(p, n_low_u, bf_cos, max_d2)
                        .map(|ch| (ch.prim, high.bvh.tri_barycentrics(ch.prim, ch.point), ch.point))
                };

                if let Some((prim, bary, p_hi)) = resolved {
                    let dh = dot(sub(p_hi, p), n_low_u);
                    // Include tangential slip when closest_oriented snapped laterally on silhouettes
                    let euclid2 = dist2(p_hi, p);
                    let eff_h2 = dh * dh + 0.5 * (euclid2 - dh * dh).max(0.0);
                    h2_sum += eff_h2;
                    h_max = h_max.max(euclid2.sqrt());

                    let hs = high.evaluate(prim, bary);
                    let c_dot = dot(hs.world_normal, n_low_u).clamp(-1.0, 1.0);
                    ne_sum += 1.0 - c_dot;
                    deg_sum += c_dot.acos().to_degrees();
                    colors[hits] = [
                        hs.base_color_lin[0] as f64,
                        hs.base_color_lin[1] as f64,
                        hs.base_color_lin[2] as f64,
                    ];
                    hits += 1;
                }
            }

            if hits == 0 {
                *slot = FaceResidual {
                    area,
                    height_rms: max_d,
                    height_max: max_d,
                    normal_energy: 1.0,
                    normal_mean_deg: 90.0,
                    color_energy: 0.0,
                    miss_share: 1.0,
                };
                return;
            }

            let inv_h = 1.0 / (hits as f64);
            let mut mean_c = [0.0f64; 3];
            for rgb in &colors[..hits] {
                for ch in 0..3 {
                    mean_c[ch] += rgb[ch] * inv_h;
                }
            }
            let mut var_c = 0.0f64;
            for rgb in &colors[..hits] {
                let dr = rgb[0] - mean_c[0];
                let dg = rgb[1] - mean_c[1];
                let db = rgb[2] - mean_c[2];
                var_c += (dr * dr + dg * dg + db * db) * inv_h;
            }

            *slot = FaceResidual {
                area,
                height_rms: (h2_sum * inv_h).sqrt(),
                height_max: h_max,
                normal_energy: ne_sum * inv_h,
                normal_mean_deg: deg_sum * inv_h,
                color_energy: var_c,
                miss_share: ((k_len - hits) as f64) / (k_len as f64),
            };
        });
    }
    crate::progress::tick(n_chunks, n_chunks);

    let mut tot_area = 0.0f64;
    let mut w_h2 = 0.0f64;
    let mut w_ne = 0.0f64;
    let mut w_deg = 0.0f64;
    let mut w_ce = 0.0f64;
    let mut w_miss = 0.0f64;
    for fr in &per_face {
        tot_area += fr.area;
        w_h2 += fr.area * fr.height_rms * fr.height_rms;
        w_ne += fr.area * fr.normal_energy;
        w_deg += fr.area * fr.normal_mean_deg;
        w_ce += fr.area * fr.color_energy;
        w_miss += fr.area * fr.miss_share;
    }
    let inv_a = if tot_area > 1e-30 { 1.0 / tot_area } else { 0.0 };
    let diag = high.bbox_diag.max(1e-12);
    let height_rms_rel = ((w_h2 * inv_a).sqrt()) / diag;
    let normal_energy_mean = w_ne * inv_a;
    let normal_deg_mean = w_deg * inv_a;
    let color_energy_mean = w_ce * inv_a;
    let miss_share_mean = w_miss * inv_a;

    let mut face_h_rels: Vec<f64> = per_face.iter().map(|fr| fr.height_rms / diag).collect();
    face_h_rels.sort_by(|a, b| a.total_cmp(b));
    let p95_i = (((face_h_rels.len().saturating_sub(1)) as f64) * 0.95).round() as usize;
    let height_p95_rel = face_h_rels.get(p95_i).copied().unwrap_or(0.0);

    let composite_residual = height_rms_rel + 0.15 * normal_energy_mean + 0.50 * miss_share_mean;

    Ok(ResidualProbeReport {
        high_faces: high.bvh.len(),
        low_faces: n_low,
        samples_per_face: k_len,
        high_bbox_diagonal: diag,
        height_rms_rel,
        height_p95_rel,
        normal_energy_mean,
        normal_deg_mean,
        color_energy_mean,
        miss_share_mean,
        composite_residual,
        probe_seconds: t0.elapsed().as_secs_f64(),
        per_face,
    })
}

/// Convenience library entry point: builds [`HighScene`] from `(high_mesh, high_attrs)` and probes `low_mesh`.
pub fn probe_residuals(
    high_mesh: TriMesh,
    high_attrs: Option<WedgeAttrs>,
    high_uv_v_up: bool,
    low_mesh: &TriMesh,
    params: &ProbeParams,
) -> Result<ResidualProbeReport> {
    let high = HighScene::build(high_mesh, high_attrs, high_uv_v_up)?;
    probe_residuals_on_scene(&high, low_mesh, params)
}
