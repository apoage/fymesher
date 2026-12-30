//! Authoritative CPU ray, shading, hemisphere (`ao`, `bent_normal`, `thickness`), and surface `curvature` kernels.
//!
//! Determinism guarantee (S3): every subsample's RNG depends strictly on `(seed, global_x, global_y, sub_idx, ray_idx)`
//! via pure `u32` integer mixing (bit-identical across 1 / 4 / 16 threads, any tile size, and WGSL `u32` shaders),
//! and per-texel accumulation iterates subsamples in deterministic ascending `sub_idx` order.

use std::f64::consts::TAU;

use rayon::prelude::*;

use crate::bake::cage::LowScene;
use crate::bake::material::{linear_to_srgb, HighScene};
use crate::bake::raster::{RasterSample, TileRaster};
use crate::bake::{BakeParams, CageMode, NormalY};
use crate::math::*;

/// Pure `u32` 4-word hash (Murmur3 finaliser): bit-identical in Rust (`1 / 4 / 16` threads) and WGSL `u32`.
#[inline]
pub(crate) fn hash4_u32(s0: u32, s1: u32, s2: u32, s3: u32) -> u32 {
    let mut h = s0
        .wrapping_mul(0x9E37_79B1)
        .wrapping_add(s1.wrapping_mul(0x85EB_CA77))
        .wrapping_add(s2.wrapping_mul(0xC2B2_AE3D))
        .wrapping_add(s3.wrapping_mul(0x27D4_EB2F));
    h ^= h >> 16;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^= h >> 16;
    h
}

#[inline]
pub(crate) fn u32_to_unit_f64(h: u32) -> f64 {
    ((h >> 8) as f64) * (1.0 / 16_777_216.0)
}

/// Duff et al. (2017) branchless revised orthonormal basis `(tangent, bitangent)` around unit `n`.
#[inline]
pub(crate) fn build_onb(n: V3) -> (V3, V3) {
    let s = if n[2] >= 0.0 { 1.0 } else { -1.0 };
    let a = -1.0 / (s + n[2]);
    let b = n[0] * n[1] * a;
    let t = [1.0 + s * n[0] * n[0] * a, s * b, -s * n[0]];
    let bt = [b, s + n[1] * n[1] * a, -n[1]];
    (t, bt)
}

/// Stratified cosine-weighted local hemisphere direction (`z > 0`) for `(seed, gx, gy, sub_idx, ray_idx, n_rays)`.
#[inline]
pub(crate) fn stratified_cosine_dir(
    seed32: u32,
    gx: u32,
    gy: u32,
    sub_idx: u32,
    ray_idx: u32,
    n_rays: u32,
) -> V3 {
    let grid = (n_rays as f64).sqrt().floor() as u32;
    let tag_u = (sub_idx << 24) | (ray_idx << 1);
    let tag_v = tag_u | 1;
    let jx = u32_to_unit_f64(hash4_u32(seed32, gx, gy, tag_u));
    let jy = u32_to_unit_f64(hash4_u32(seed32, gx, gy, tag_v));
    let (u1, u2) = if grid >= 1 && ray_idx < grid * grid {
        let ix = ray_idx % grid;
        let iy = ray_idx / grid;
        let inv_g = 1.0 / (grid as f64);
        (((ix as f64) + jx) * inv_g, ((iy as f64) + jy) * inv_g)
    } else {
        (jx, jy)
    };
    let r = u1.clamp(0.0, 1.0).sqrt();
    let phi = TAU * u2;
    let (sin_p, cos_p) = phi.sin_cos();
    let z = (1.0 - u1).max(1e-6).sqrt();
    [r * cos_p, r * sin_p, z]
}

/// Interpolated low-surface frame & cage ray for one [`RasterSample`].
#[derive(Clone, Copy, Debug)]
pub struct CorrespondenceQuery {
    pub p_low: V3,
    pub v_n: V3,
    pub n_shade: V3,
    pub v_t: V3,
    pub sign: f64,
    pub ray_origin: V3,
    pub ray_dir: V3,
    pub t_max: f64,
    pub part_id: u32,
}

/// Resolved point on the high mesh for one subsample.
#[derive(Clone, Copy, Debug)]
pub struct CorrespondenceHit {
    pub prim: u32,
    pub bary: [f64; 3],
    pub point: V3,
    /// No cage ray reached the high mesh: the point comes from the outward ray or the closest-point search (FYM-FIX347).
    pub fallback: bool,
}

/// Build the exact [`CorrespondenceQuery`] for one [`RasterSample`].
pub fn build_query(low: &LowScene, s: &RasterSample, cage_mode: CageMode) -> CorrespondenceQuery {
    let f = s.low_face as usize;
    let tri = low.mesh.triangles[f];
    let b = s.bary;
    let (p0, p1, p2) = (
        low.mesh.positions[tri[0] as usize],
        low.mesh.positions[tri[1] as usize],
        low.mesh.positions[tri[2] as usize],
    );
    let p_low = [
        b[0] * p0[0] + b[1] * p1[0] + b[2] * p2[0],
        b[0] * p0[1] + b[1] * p1[1] + b[2] * p2[1],
        b[0] * p0[2] + b[1] * p1[2] + b[2] * p2[2],
    ];
    let base = 3 * f;
    let (n0, n1, n2) = (
        low.corner_normals[base],
        low.corner_normals[base + 1],
        low.corner_normals[base + 2],
    );
    let v_n = [
        b[0] * n0[0] as f64 + b[1] * n1[0] as f64 + b[2] * n2[0] as f64,
        b[0] * n0[1] as f64 + b[1] * n1[1] as f64 + b[2] * n2[1] as f64,
        b[0] * n0[2] as f64 + b[1] * n1[2] as f64 + b[2] * n2[2] as f64,
    ];
    let nl = norm(v_n);
    let n_shade = if nl > 1e-20 { scale(v_n, 1.0 / nl) } else { [0.0, 0.0, 1.0] };

    let (t0, t1, t2) = (
        low.corner_tangents[base],
        low.corner_tangents[base + 1],
        low.corner_tangents[base + 2],
    );
    let v_t = [
        b[0] * t0[0] as f64 + b[1] * t1[0] as f64 + b[2] * t2[0] as f64,
        b[0] * t0[1] as f64 + b[1] * t1[1] as f64 + b[2] * t2[1] as f64,
        b[0] * t0[2] as f64 + b[1] * t1[2] as f64 + b[2] * t2[2] as f64,
    ];
    let sign = if t0[3] < 0.0 { -1.0 } else { 1.0 };

    // Survey mode extrudes along the watertight angle-weighted welded cage normal;
    // Auto / Fixed match Blender Cycles' `use_cage=False` extrusion along the interpolated shading normal.
    let (cage_dir, d_cage) = match cage_mode {
        CageMode::Survey => {
            let (c0, c1, c2) = (
                low.vert_cage_dir[tri[0] as usize],
                low.vert_cage_dir[tri[1] as usize],
                low.vert_cage_dir[tri[2] as usize],
            );
            let raw_c = [
                b[0] * c0[0] + b[1] * c1[0] + b[2] * c2[0],
                b[0] * c0[1] + b[1] * c1[1] + b[2] * c2[1],
                b[0] * c0[2] + b[1] * c1[2] + b[2] * c2[2],
            ];
            let cl = norm(raw_c);
            let dir = if cl > 1e-20 { scale(raw_c, 1.0 / cl) } else { n_shade };
            let d = b[0] * low.vert_cage_offset[tri[0] as usize]
                + b[1] * low.vert_cage_offset[tri[1] as usize]
                + b[2] * low.vert_cage_offset[tri[2] as usize];
            (dir, d)
        }
        CageMode::Auto | CageMode::Fixed(_) => {
            let d = low.vert_cage_offset[tri[0] as usize];
            (n_shade, d)
        }
    };

    let ray_origin = add(p_low, scale(cage_dir, d_cage));
    let ray_dir = neg(cage_dir);
    let t_max = d_cage + low.inward_reach;
    let part_id = low.face_part.get(f).copied().unwrap_or(u32::MAX);

    CorrespondenceQuery {
        p_low,
        v_n,
        n_shade,
        v_t,
        sign,
        ray_origin,
        ray_dir,
        t_max,
        part_id,
    }
}

/// FYM-BK3v: first oriented hit that is not on a cut-out (alpha-MASK below cutoff) texel of the high mesh: a hit on
/// a transparent part restarts the ray just past it (at most 64 times, then no hit).
fn first_hit_opaque(
    high: &HighScene,
    o: V3,
    d: V3,
    tmax: f64,
    n_ref: V3,
    backface_cos: f64,
) -> Option<(crate::bvh::RayHit, [f64; 3])> {
    let mut tmin = 0.0;
    let step = (1e-7 * high.bbox_diag).max(1e-12);
    for _ in 0..64 {
        let (rh, bary) = high.bvh.first_hit_oriented(o, d, tmin, tmax, n_ref, backface_cos)?;
        if !high.is_cutout(rh.prim, bary) {
            return Some((rh, bary));
        }
        tmin = rh.t + step;
    }
    None
}

/// FYM-BK5: first hit along `o + t d` (`t` in `(0, tmax]`) that is not on a cut-out (alpha-MASK below cutoff) texel;
/// a hit on a transparent part restarts the ray just past it (at most 64 times, then no hit, as [`first_hit_opaque`]).
/// Highs without an alpha-MASK material take the plain BVH query unchanged.
fn hemi_first_hit_opaque(high: &HighScene, o: V3, d: V3, tmax: f64) -> Option<f64> {
    if !high.has_mask {
        return high.bvh.first_hit(o, d, 0.0, tmax).map(|rh| rh.t);
    }
    let mut tmin = 0.0;
    let step = (1e-7 * high.bbox_diag).max(1e-12);
    for _ in 0..64 {
        let rh = high.bvh.first_hit(o, d, tmin, tmax)?;
        let bary = high.bvh.tri_barycentrics(rh.prim, add(o, scale(d, rh.t)));
        if !high.is_cutout(rh.prim, bary) {
            return Some(rh.t);
        }
        tmin = rh.t + step;
    }
    None
}

/// FYM-BK5: is `o + t d` (`t` in `(0, tmax]`) blocked by an opaque texel? Cut-out (alpha-MASK) texels do not occlude.
/// FYM-BK7: without cut-outs the rays of one subsample (one origin) share an occluder cache `hint`
/// ([`crate::bvh::Bvh::occluded_hinted_tmax`], exactly `occluded`; Haines and Greenberg 1986 "shadow cache").
fn hemi_occluded_opaque(high: &HighScene, o: V3, d: V3, tmax: f64, hint: &mut u32) -> bool {
    if !high.has_mask {
        if ao_walk() == AoWalk::Plain {
            return high.bvh.occluded(o, d, 0.0, tmax);
        }
        return high.bvh.occluded_hinted_tmax(high.bvh.parents_cached(), o, d, tmax, hint, AO_HINT_UP);
    }
    hemi_first_hit_opaque(high, o, d, tmax).is_some()
}

/// FYM-BK7: ancestor level the occluder cache restarts from (the value `clean`'s ray hint uses by default).
const AO_HINT_UP: u32 = 4;

/// FYM-BK7: how the AO / bent-normal rays of one subsample walk the BVH. All three give the same bytes (each is
/// exactly `Bvh::occluded` per ray); `FYMESHER_BAKE_AO_WALK=plain|hint|packet|packet_base` picks one for timing
/// (default packet).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AoWalk {
    /// one root walk per ray (pre-BK7)
    Plain,
    /// one walk per ray with the occluder cache of the previous blocked ray
    Hint,
    /// one walk per packet of up to 16 rays from the same origin (`Bvh::occluded_packet`; AVX2 lanes when the CPU
    /// has them)
    Packet,
    /// [`AoWalk::Packet`] compiled for the baseline ISA only (`packet_base`)
    PacketBase,
}

pub fn ao_walk() -> AoWalk {
    static V: std::sync::OnceLock<AoWalk> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("FYMESHER_BAKE_AO_WALK").as_deref().map(str::trim) {
        Ok("plain") => AoWalk::Plain,
        Ok("hint") => AoWalk::Hint,
        Ok("packet_base") => AoWalk::PacketBase,
        _ => AoWalk::Packet,
    })
}

/// A tangent wall is not a surface over the texel. Keep a stricter caller threshold.
pub(super) fn facing_cos(backface_cos: f64) -> f64 {
    backface_cos.max(f64::EPSILON)
}

/// A permitted cage hit always precedes any fallback, even a closer lateral card.
pub fn trace_one_correspondence_cpu(
    high: &HighScene,
    q: &CorrespondenceQuery,
    backface_cos: f64,
    closest_fallback: bool,
    max_fallback_dist: f64,
) -> Option<CorrespondenceHit> {
    let filtered = q.part_id != u32::MAX && !high.face_part.is_empty();
    let ray = |cos: f64, fallback: bool| {
        let (o, d, limit) = if fallback {
            (q.p_low, neg(q.ray_dir), max_fallback_dist)
        } else {
            (q.ray_origin, q.ray_dir, q.t_max)
        };
        let (rh, bary) = if filtered {
            let rh = high.bvh.first_hit_filter(o, d, 0.0, limit, &|prim| {
                high.face_part.get(prim as usize) == Some(&q.part_id)
                    && dot(high.bvh.tri_unit_normal(prim), q.n_shade) >= cos
            })?;
            (rh, high.bvh.tri_barycentrics(rh.prim, add(o, scale(d, rh.t))))
        } else {
            first_hit_opaque(high, o, d, limit, q.n_shade, cos)?
        };
        Some(CorrespondenceHit { prim: rh.prim, bary, point: add(o, scale(d, rh.t)), fallback })
    };
    let facing = facing_cos(backface_cos);
    let unrestricted = backface_cos == -1.0;
    if let Some(hit) = ray(facing, false) {
        return Some(hit);
    }
    if unrestricted || (backface_cos < 0.0 && high.double_sided) {
        if let Some(hit) = ray(-1.0, false) {
            // Allow f32 round-trip error per coordinate: translating X must
            // not widen the gap allowed between two walls separated in Z.
            let coincident = (0..3).all(|i| {
                let tol = (1e-7 * high.bbox_diag).max(f32::EPSILON as f64 * q.p_low[i].abs());
                (hit.point[i] - q.p_low[i]).abs() <= tol
            });
            let mat = high.face_material.get(hit.prim as usize).copied().unwrap_or(0);
            if unrestricted || (coincident && high.materials.get(mat as usize).is_none_or(|m| m.double_sided)) {
                return Some(hit);
            }
        }
    }
    if !closest_fallback {
        return None;
    }
    let outward = ray(facing, true).or_else(|| if unrestricted { ray(-1.0, true) } else { None });
    if outward.is_some() || filtered {
        return outward;
    }
    let closest = |cos| {
        let ch = high.bvh.closest_oriented(q.p_low, q.n_shade, cos, max_fallback_dist * max_fallback_dist)?;
        let bary = high.bvh.tri_barycentrics(ch.prim, ch.point);
        (!high.is_cutout(ch.prim, bary)).then_some(CorrespondenceHit {
            prim: ch.prim, bary, point: ch.point, fallback: true,
        })
    };
    closest(facing).or_else(|| if unrestricted { closest(-1.0) } else { None })
}

/// Trace all correspondence queries of a tile in parallel on CPU.
pub fn trace_correspondence_tile_cpu(
    high: &HighScene,
    queries: &[CorrespondenceQuery],
    backface_cos: f64,
    closest_fallback: bool,
    max_fallback_dist: f64,
) -> Vec<Option<CorrespondenceHit>> {
    queries
        .par_iter()
        .map(|q| trace_one_correspondence_cpu(high, q, backface_cos, closest_fallback, max_fallback_dist))
        .collect()
}

/// Result of hemisphere ray queries (`ao`, `bent_normal`, `thickness`) for one hit subsample.
#[derive(Clone, Copy, Debug)]
pub struct HemisphereEval {
    pub ao: f32,
    pub bent_world: V3,
    pub thickness: f32,
}

#[allow(clippy::too_many_arguments)]
pub fn eval_hemisphere_one_cpu(
    high: &HighScene,
    hit_point: V3,
    geom_normal: V3,
    world_normal: V3,
    gx: u32,
    gy: u32,
    sub_idx: u8,
    seed: u64,
    n_rays: u32,
    need_ao_or_bent: bool,
    need_thickness: bool,
    ao_dist: f64,
    thickness_dist: f64,
) -> HemisphereEval {
    let eps = (1e-4 * high.bbox_diag).max(1e-8);
    let seed32 = (seed as u32) ^ ((seed >> 32) as u32);
    let mut ao_val = 1.0f32;
    let mut bent_world = world_normal;
    if need_ao_or_bent {
        let (t_axis, b_axis) = build_onb(world_normal);
        let origin = add(hit_point, scale(geom_normal, eps));
        let mut unocc = 0u32;
        let mut valid = 0u32;
        let mut bent_acc = [0.0f64; 3];
        let mut hint = u32::MAX;
        let packet = !high.has_mask && matches!(ao_walk(), AoWalk::Packet | AoWalk::PacketBase);
        let mut dirs: Vec<V3> = Vec::with_capacity(if packet { n_rays as usize } else { 0 });
        for r in 0..n_rays {
            let loc = stratified_cosine_dir(seed32, gx, gy, sub_idx as u32, r, n_rays);
            let dir = normalize([
                loc[0] * t_axis[0] + loc[1] * b_axis[0] + loc[2] * world_normal[0],
                loc[0] * t_axis[1] + loc[1] * b_axis[1] + loc[2] * world_normal[1],
                loc[0] * t_axis[2] + loc[1] * b_axis[2] + loc[2] * world_normal[2],
            ]);
            // Guard against normal-map grazing self-shadowing behind the true geometric triangle plane
            if dot(dir, geom_normal) <= 1e-3 {
                continue;
            }
            valid += 1;
            if packet {
                dirs.push(dir);
            } else if !hemi_occluded_opaque(high, origin, dir, ao_dist, &mut hint) {
                unocc += 1;
                bent_acc = add(bent_acc, dir);
            }
        }
        if packet {
            // FYM-BK7: the same per-ray answers in packets; accumulated in ray order (same f64 sums)
            for chunk in dirs.chunks(crate::bvh::PACKET_MAX) {
                let blocked = if ao_walk() == AoWalk::PacketBase {
                    high.bvh.occluded_packet_base(origin, chunk, ao_dist)
                } else {
                    high.bvh.occluded_packet(origin, chunk, ao_dist)
                };
                for (i, &dir) in chunk.iter().enumerate() {
                    if blocked & (1 << i) == 0 {
                        unocc += 1;
                        bent_acc = add(bent_acc, dir);
                    }
                }
            }
        }
        if valid > 0 {
            ao_val = (unocc as f32) / (valid as f32);
        }
        let bl = norm(bent_acc);
        if bl > 1e-12 {
            bent_world = scale(bent_acc, 1.0 / bl);
        }
    }

    let mut thick_norm = 1.0f32;
    if need_thickness {
        let in_n = neg(geom_normal);
        let (t_axis, b_axis) = build_onb(in_n);
        let origin = add(hit_point, scale(in_n, eps));
        let mut dist_sum = 0.0f64;
        for r in 0..n_rays {
            // Offset seed tag so inward rays use an independent sequence from outward AO rays
            let loc = stratified_cosine_dir(seed32 ^ 0xA5A5_5A5A, gx, gy, sub_idx as u32, r, n_rays);
            let dir = normalize([
                loc[0] * t_axis[0] + loc[1] * b_axis[0] + loc[2] * in_n[0],
                loc[0] * t_axis[1] + loc[1] * b_axis[1] + loc[2] * in_n[1],
                loc[0] * t_axis[2] + loc[1] * b_axis[2] + loc[2] * in_n[2],
            ]);
            let d = hemi_first_hit_opaque(high, origin, dir, thickness_dist).unwrap_or(thickness_dist);
            dist_sum += d;
        }
        thick_norm = ((dist_sum / (n_rays.max(1) as f64)) / thickness_dist.max(1e-12)).clamp(0.0, 1.0) as f32;
    }

    HemisphereEval { ao: ao_val, bent_world, thickness: thick_norm }
}

/// Evaluate local mean surface curvature in `[0, 1]` (`0.5` = flat, `> 0.5` = convex ridge, `< 0.5` = concave valley)
/// using 4 tangent-plane BVH surface probes (`0 extra bytes/triangle` on 50 M-triangle meshes).
pub fn eval_curvature_one(high: &HighScene, prim: u32, hit_point: V3, world_normal: V3, radius: f64) -> f32 {
    let tri_edge = match high.bvh.prim(prim) {
        crate::bvh::Prim::Tri(a, b, c) => (dist(a, b) + dist(b, c) + dist(c, a)) / 3.0,
        _ => 0.0,
    };
    let r = radius.max(1.35 * tri_edge).max(1e-8);
    let l_char = (0.08 * high.bbox_diag).max(r);
    let (t_axis, b_axis) = build_onb(world_normal);
    let search_r2 = (3.5 * r) * (3.5 * r);
    let mut acc = 0.0f64;
    let mut cnt = 0usize;
    for dir in [t_axis, neg(t_axis), b_axis, neg(b_axis)] {
        let probe = add(hit_point, scale(dir, r));
        if let Some(ch) = high.bvh.closest_oriented(probe, world_normal, -0.5, search_r2) {
            let diff = sub(ch.point, hit_point);
            let d2 = norm2(diff);
            if d2 <= 1e-24 {
                continue;
            }
            // Resolution-invariant discrete normal curvature `kappa = -2 * dot(diff, N) / ||diff||^2`
            let kappa_drop = -2.0 * dot(diff, world_normal) / d2;
            let bary = high.bvh.tri_barycentrics(ch.prim, ch.point);
            let n_q = high.evaluate(ch.prim, bary).world_normal;
            let kappa_nrm = dot(sub(n_q, world_normal), dir) / d2.sqrt();
            let kappa = if d2.sqrt() > 0.5 * tri_edge {
                0.65 * kappa_drop + 0.35 * kappa_nrm
            } else {
                kappa_drop
            };
            acc += kappa * l_char;
            cnt += 1;
        }
    }
    if cnt == 0 {
        return 0.5;
    }
    let mean_curv = acc / (cnt as f64);
    let mapped = 0.5 + 0.5 * (mean_curv / (1.0 + mean_curv.abs()));
    mapped.clamp(0.0, 1.0) as f32
}

/// Deterministic high-contrast sRGB color for an integer ID (`1..`).
#[inline]
pub fn id_to_rgb(domain_id: u32) -> [f32; 3] {
    let h = hash4_u32(0x4944_4D41, domain_id, domain_id.wrapping_add(1), 0xB47E);
    // Golden-ratio hue + vivid saturation/value so every ID stands out clearly from black miss background
    let hue = (((domain_id as f64) * 0.618_033_988_749_895) + ((h & 0xFF) as f64 / 2048.0)).fract() * 6.0;
    let sat = 0.65 + 0.30 * (((h >> 8) & 0xFF) as f64 / 255.0);
    let val = 0.72 + 0.25 * (((h >> 16) & 0xFF) as f64 / 255.0);
    let c = val * sat;
    let x = c * (1.0 - (hue.rem_euclid(2.0) - 1.0).abs());
    let m = val - c;
    let (r, g, b) = match hue as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    [(r + m) as f32, (g + m) as f32, (b + m) as f32]
}

/// Active per-tile outputs before global height scaling & gutter dilation.
#[derive(Default)]
pub struct TileShadedBuffers {
    pub hit_mask: Vec<bool>,
    /// Texels with at least one subsample reached by a cage ray; `hit_mask` also holds the fallback-filled ones.
    pub ray_mask: Vec<bool>,
    pub normal: Vec<[f32; 3]>,
    pub height_raw: Vec<f32>,
    pub color: Vec<f32>, // 3 or 4 channels per texel
    pub position: Vec<[f32; 3]>,
    pub id_rgb: Vec<[f32; 3]>,
    pub ao: Vec<f32>,
    pub bent_normal: Vec<[f32; 3]>,
    pub thickness: Vec<f32>,
    pub curvature: Vec<f32>,
    pub metal_rough: Vec<[f32; 3]>,
    pub emission: Vec<[f32; 3]>,
}

/// Active map flags so inner loops pay zero work and zero memory for unrequested maps.
#[derive(Clone, Copy, Debug, Default)]
pub struct ActiveMaps {
    pub normal: bool,
    pub height: bool,
    pub color: bool,
    pub color_alpha: bool,
    pub position: bool,
    pub id: bool,
    pub ao: bool,
    pub bent_normal: bool,
    pub thickness: bool,
    pub curvature: bool,
    pub metal_rough: bool,
    pub emission: bool,
}

/// Shade & reduce a tile from its pre-traced correspondence hits and optional pre-traced GPU hemisphere results.
#[allow(clippy::too_many_arguments)]
pub fn shade_and_reduce_tile(
    high: &HighScene,
    low: &LowScene,
    tr: &TileRaster,
    queries: &[CorrespondenceQuery],
    hits: &[Option<CorrespondenceHit>],
    gpu_hemi: Option<&[Option<HemisphereEval>]>,
    params: &BakeParams,
    act: ActiveMaps,
) -> TileShadedBuffers {
    let n_tex = (tr.rect.w * tr.rect.h) as usize;
    let n_samp = tr.samples.len();
    let need_hemi = act.ao || act.bent_normal || act.thickness;
    let ao_dist = params.ao_distance.unwrap_or(0.10 * high.bbox_diag).max(1e-8);
    let thick_dist = params.thickness_distance.unwrap_or(0.25 * high.bbox_diag).max(1e-8);
    let curv_rad = (1.5 * low.texel_world_size).clamp(1e-4 * high.bbox_diag, 0.015 * high.bbox_diag);
    let rays_per_sub = params
        .rays
        .div_ceil((params.supersample * params.supersample).max(1))
        .max(1);

    #[derive(Clone, Copy, Default)]
    struct SampleOut {
        hit: bool,
        fallback: bool,
        nt: [f32; 3],
        h_raw: f32,
        col: [f32; 4],
        pos01: [f32; 3],
        id_rgb: [f32; 3],
        ao: f32,
        bent_nt: [f32; 3],
        thick: f32,
        curv: f32,
        mr: [f32; 3],
        em: [f32; 3],
    }

    let bbox_span = [
        (high.bbox_max[0] - high.bbox_min[0]).max(1e-12),
        (high.bbox_max[1] - high.bbox_min[1]).max(1e-12),
        (high.bbox_max[2] - high.bbox_min[2]).max(1e-12),
    ];

    let sample_outs: Vec<SampleOut> = (0..n_samp)
        .into_par_iter()
        .map(|si| {
            let Some(ch) = &hits[si] else {
                return SampleOut::default();
            };
            let s = &tr.samples[si];
            let q = &queries[si];
            // A closest point can be on the rim of a hole, many texels sideways from
            // the projection. On a folded/double wall even a facing rim triangle can
            // smear the inside across the cap. Check the projection first. Over
            // empty space only a steep rim (more sideways than facing) warrants
            // a second proximity search; a thin part's aligned edge is usable.
            if ch.fallback && params.backface_cos > -1.0 {
                let slip = norm(cross(sub(ch.point, q.p_low), q.ray_dir));
                if slip > low.texel_world_size {
                    let opposite = neg(q.n_shade);
                    if first_hit_opaque(high, q.ray_origin, q.ray_dir, q.t_max, opposite, f64::EPSILON).is_some() {
                        return SampleOut::default();
                    }
                    let alignment = dot(high.bvh.tri_unit_normal(ch.prim), q.n_shade);
                    if alignment < std::f64::consts::FRAC_1_SQRT_2
                        && high.bvh.closest_oriented(ch.point, opposite, f64::EPSILON, slip * slip).is_some_and(|h| {
                            !high.has_mask || !high.is_cutout(h.prim, high.bvh.tri_barycentrics(h.prim, h.point))
                        })
                    {
                        return SampleOut::default();
                    }
                }
            }
            let mut hs = high.evaluate(ch.prim, ch.bary);
            // Shade a permitted sheet back from the low's side, including AO.
            let sheet_back = dot(hs.geom_normal, q.n_shade) < 0.0;
            if sheet_back {
                hs.geom_normal = neg(hs.geom_normal);
                hs.world_normal = neg(hs.world_normal);
            }
            let mut so = SampleOut { hit: true, fallback: ch.fallback, ..Default::default() };

            if act.normal {
                let mut nt = fymesher_mikk::world_to_tangent_exact(hs.world_normal, q.v_n, q.v_t, q.sign);
                if params.normal_y == NormalY::DirectX {
                    nt[1] = -nt[1];
                }
                so.nt = [nt[0] as f32, nt[1] as f32, nt[2] as f32];
            }
            if act.height {
                so.h_raw = dot(sub(ch.point, q.p_low), q.n_shade) as f32;
            }
            if act.color {
                so.col = hs.base_color_lin;
            }
            if act.position {
                so.pos01 = [
                    ((ch.point[0] - high.bbox_min[0]) / bbox_span[0]).clamp(0.0, 1.0) as f32,
                    ((ch.point[1] - high.bbox_min[1]) / bbox_span[1]).clamp(0.0, 1.0) as f32,
                    ((ch.point[2] - high.bbox_min[2]) / bbox_span[2]).clamp(0.0, 1.0) as f32,
                ];
            }
            if act.id {
                let dom_id = if !high.face_part.is_empty() {
                    high.face_part[ch.prim as usize]
                } else if high.has_multiple_materials {
                    hs.mat_id
                } else {
                    ch.prim
                };
                so.id_rgb = id_to_rgb(dom_id);
            }
            if act.metal_rough {
                so.mr = [1.0, hs.roughness, hs.metallic];
            }
            if act.emission {
                so.em = hs.emission_lin;
            }
            if need_hemi {
                // GPU hemisphere samples were generated about the unflipped high normal.
                let he = if let Some(gh) = gpu_hemi.filter(|_| !sheet_back).and_then(|g| g[si]) {
                    gh
                } else {
                    eval_hemisphere_one_cpu(
                        high,
                        ch.point,
                        hs.geom_normal,
                        hs.world_normal,
                        s.gx,
                        s.gy,
                        s.sub_idx,
                        params.seed,
                        rays_per_sub,
                        act.ao || act.bent_normal,
                        act.thickness,
                        ao_dist,
                        thick_dist,
                    )
                };
                so.ao = he.ao;
                if act.bent_normal {
                    let mut bnt = fymesher_mikk::world_to_tangent_exact(he.bent_world, q.v_n, q.v_t, q.sign);
                    if params.normal_y == NormalY::DirectX {
                        bnt[1] = -bnt[1];
                    }
                    so.bent_nt = [bnt[0] as f32, bnt[1] as f32, bnt[2] as f32];
                }
                so.thick = he.thickness;
            }
            if act.curvature {
                so.curv = eval_curvature_one(high, ch.prim, ch.point, hs.world_normal, curv_rad);
            }
            so
        })
        .collect();

    let color_ch = if act.color_alpha { 4 } else { 3 };
    let mut out = TileShadedBuffers {
        hit_mask: vec![false; n_tex],
        ray_mask: vec![false; n_tex],
        normal: if act.normal { vec![[0.5, 0.5, 1.0]; n_tex] } else { Vec::new() },
        height_raw: if act.height { vec![0.0; n_tex] } else { Vec::new() },
        color: if act.color { vec![0.0; n_tex * color_ch] } else { Vec::new() },
        position: if act.position { vec![[0.0; 3]; n_tex] } else { Vec::new() },
        id_rgb: if act.id { vec![[0.0; 3]; n_tex] } else { Vec::new() },
        ao: if act.ao { vec![1.0; n_tex] } else { Vec::new() },
        bent_normal: if act.bent_normal { vec![[0.5, 0.5, 1.0]; n_tex] } else { Vec::new() },
        thickness: if act.thickness { vec![0.0; n_tex] } else { Vec::new() },
        curvature: if act.curvature { vec![0.5; n_tex] } else { Vec::new() },
        metal_rough: if act.metal_rough { vec![[1.0, 1.0, 0.0]; n_tex] } else { Vec::new() },
        emission: if act.emission { vec![[0.0; 3]; n_tex] } else { Vec::new() },
    };

    // Deterministic sequential grouping over `samples` (which are sorted by `(local_texel, sub_idx)`!)
    let mut idx = 0usize;
    while idx < n_samp {
        let ltex = tr.samples[idx].local_texel as usize;
        let end = {
            let mut j = idx + 1;
            while j < n_samp && (tr.samples[j].local_texel as usize) == ltex {
                j += 1;
            }
            j
        };
        let mut hit_cnt = 0u32;
        let mut nt_acc = [0.0f64; 3];
        let mut h_acc = 0.0f64;
        let mut col_acc = [0.0f64; 4];
        let mut pos_acc = [0.0f64; 3];
        let mut id_first: Option<[f32; 3]> = None;
        let mut ao_acc = 0.0f64;
        let mut bnt_acc = [0.0f64; 3];
        let mut thick_acc = 0.0f64;
        let mut curv_acc = 0.0f64;
        let mut mr_acc = [0.0f64; 3];
        let mut em_acc = [0.0f64; 3];

        for so in &sample_outs[idx..end] {
            if !so.hit {
                continue;
            }
            hit_cnt += 1;
            if act.normal {
                for k in 0..3 {
                    nt_acc[k] += so.nt[k] as f64;
                }
            }
            if act.height {
                h_acc += so.h_raw as f64;
            }
            if act.color {
                for k in 0..4 {
                    col_acc[k] += so.col[k] as f64;
                }
            }
            if act.position {
                for k in 0..3 {
                    pos_acc[k] += so.pos01[k] as f64;
                }
            }
            if act.id && id_first.is_none() {
                // ID maps never blend discrete IDs across subsamples (avoids phantom intermediate colors on edges!)
                id_first = Some(so.id_rgb);
            }
            if act.ao {
                ao_acc += so.ao as f64;
            }
            if act.bent_normal {
                for k in 0..3 {
                    bnt_acc[k] += so.bent_nt[k] as f64;
                }
            }
            if act.thickness {
                thick_acc += so.thick as f64;
            }
            if act.curvature {
                curv_acc += so.curv as f64;
            }
            if act.metal_rough {
                for k in 0..3 {
                    mr_acc[k] += so.mr[k] as f64;
                }
            }
            if act.emission {
                for k in 0..3 {
                    em_acc[k] += so.em[k] as f64;
                }
            }
        }

        if hit_cnt > 0 {
            let inv = 1.0 / (hit_cnt as f64);
            out.hit_mask[ltex] = true;
            out.ray_mask[ltex] = sample_outs[idx..end].iter().any(|so| so.hit && !so.fallback);
            if act.normal {
                // Re-normalise supersampled tangent normal before encoding `[0, 1]` (H4!)
                let nl = norm(nt_acc);
                let un = if nl > 1e-20 { scale(nt_acc, 1.0 / nl) } else { [0.0, 0.0, 1.0] };
                out.normal[ltex] = [
                    (0.5 * un[0] + 0.5).clamp(0.0, 1.0) as f32,
                    (0.5 * un[1] + 0.5).clamp(0.0, 1.0) as f32,
                    (0.5 * un[2] + 0.5).clamp(0.0, 1.0) as f32,
                ];
            }
            if act.height {
                out.height_raw[ltex] = (h_acc * inv) as f32;
            }
            if act.color {
                // Average in scene-linear light, then convert RGB to sRGB (alpha stays linear)
                let base = ltex * color_ch;
                out.color[base] = linear_to_srgb((col_acc[0] * inv) as f32);
                out.color[base + 1] = linear_to_srgb((col_acc[1] * inv) as f32);
                out.color[base + 2] = linear_to_srgb((col_acc[2] * inv) as f32);
                if color_ch == 4 {
                    out.color[base + 3] = (col_acc[3] * inv).clamp(0.0, 1.0) as f32;
                }
            }
            if act.position {
                out.position[ltex] = [
                    (pos_acc[0] * inv).clamp(0.0, 1.0) as f32,
                    (pos_acc[1] * inv).clamp(0.0, 1.0) as f32,
                    (pos_acc[2] * inv).clamp(0.0, 1.0) as f32,
                ];
            }
            if act.id {
                out.id_rgb[ltex] = id_first.unwrap_or([0.0; 3]);
            }
            if act.ao {
                out.ao[ltex] = (ao_acc * inv).clamp(0.0, 1.0) as f32;
            }
            if act.bent_normal {
                let bl = norm(bnt_acc);
                let ub = if bl > 1e-20 { scale(bnt_acc, 1.0 / bl) } else { [0.0, 0.0, 1.0] };
                out.bent_normal[ltex] = [
                    (0.5 * ub[0] + 0.5).clamp(0.0, 1.0) as f32,
                    (0.5 * ub[1] + 0.5).clamp(0.0, 1.0) as f32,
                    (0.5 * ub[2] + 0.5).clamp(0.0, 1.0) as f32,
                ];
            }
            if act.thickness {
                out.thickness[ltex] = (thick_acc * inv).clamp(0.0, 1.0) as f32;
            }
            if act.curvature {
                out.curvature[ltex] = (curv_acc * inv).clamp(0.0, 1.0) as f32;
            }
            if act.metal_rough {
                out.metal_rough[ltex] = [
                    (mr_acc[0] * inv).clamp(0.0, 1.0) as f32,
                    (mr_acc[1] * inv).clamp(0.0, 1.0) as f32,
                    (mr_acc[2] * inv).clamp(0.0, 1.0) as f32,
                ];
            }
            if act.emission {
                out.emission[ltex] = [
                    linear_to_srgb((em_acc[0] * inv) as f32),
                    linear_to_srgb((em_acc[1] * inv) as f32),
                    linear_to_srgb((em_acc[2] * inv) as f32),
                ];
            }
        }
        idx = end;
    }

    out
}
