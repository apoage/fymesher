//! Tiled UV-space rasteriser with supersampling (`1x1`, `2x2` RGSS, `4x4`) and exact 2D SAT conservative edge coverage.
//!
//! Both the CPU and `wgpu` GPU ray stages consume the exact deterministic [`TileRaster`] sample list per tile.

use crate::bake::cage::LowScene;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileRect {
    pub x0: u32,
    pub y0: u32,
    pub w: u32,
    pub h: u32,
}

/// One surface subsample inside a tile (`local_texel = ly * tile.w + lx`).
#[derive(Clone, Copy, Debug)]
pub struct RasterSample {
    pub local_texel: u32,
    pub gx: u32,
    pub gy: u32,
    pub sub_idx: u8,
    pub low_face: u32,
    pub bary: [f64; 3],
}

/// All rasterised subsamples of one `[x0, x0+w) x [y0, y0+h)` tile.
pub struct TileRaster {
    pub rect: TileRect,
    /// `true` if the texel's center (or conservative edge box) is covered by at least one UV triangle (`w * h`).
    pub uv_covered: Vec<bool>,
    /// Number of texels in this tile whose center lies strictly inside `>= 2` UV triangles.
    pub overlap_texels: usize,
    /// Deterministic ordered subsamples (sorted by `(local_texel, sub_idx)`).
    pub samples: Vec<RasterSample>,
}

/// Pre-binned tile index over a single `[u_off, u_off + 1] x [v_off, v_off + 1]` UV square (supports both `[0, 1]^2`
/// and UDIM tiles `(u_off, v_off)`).
pub struct TileIndex {
    pub size: u32,
    pub tile_size: u32,
    pub u_offset: f64,
    pub v_offset: f64,
    pub tiles: Vec<TileRect>,
    pub tile_tris: Vec<Vec<u32>>,
}

impl TileIndex {
    pub fn build(low: &LowScene, size: u32, tile_size: u32, u_offset: f64, v_offset: f64) -> Self {
        let ts = tile_size.min(size).max(1);
        let nx = size.div_ceil(ts);
        let ny = size.div_ceil(ts);
        let mut tiles = Vec::with_capacity((nx * ny) as usize);
        for ty in 0..ny {
            let y0 = ty * ts;
            let h = (size - y0).min(ts);
            for tx in 0..nx {
                let x0 = tx * ts;
                let w = (size - x0).min(ts);
                tiles.push(TileRect { x0, y0, w, h });
            }
        }
        let mut tile_tris = vec![Vec::new(); tiles.len()];
        let s = size as f64;
        for f in 0..low.mesh.n_faces() {
            let u0 = low.corner_uvs[3 * f];
            let u1 = low.corner_uvs[3 * f + 1];
            let u2 = low.corner_uvs[3 * f + 2];
            let px = [
                (u0[0] as f64 - u_offset) * s,
                (u1[0] as f64 - u_offset) * s,
                (u2[0] as f64 - u_offset) * s,
            ];
            let py = [
                (u0[1] as f64 - v_offset) * s,
                (u1[1] as f64 - v_offset) * s,
                (u2[1] as f64 - v_offset) * s,
            ];
            let min_x = px[0].min(px[1]).min(px[2]);
            let max_x = px[0].max(px[1]).max(px[2]);
            let min_y = py[0].min(py[1]).min(py[2]);
            let max_y = py[0].max(py[1]).max(py[2]);
            if max_x < -0.5 || min_x > s + 0.5 || max_y < -0.5 || min_y > s + 0.5 {
                continue;
            }
            let tx0 = ((min_x - 0.5).floor().max(0.0) as u32 / ts).min(nx - 1);
            let tx1 = ((max_x + 0.5).floor().max(0.0) as u32 / ts).min(nx - 1);
            let ty0 = ((min_y - 0.5).floor().max(0.0) as u32 / ts).min(ny - 1);
            let ty1 = ((max_y + 0.5).floor().max(0.0) as u32 / ts).min(ny - 1);
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    tile_tris[(ty * nx + tx) as usize].push(f as u32);
                }
            }
        }
        Self { size, tile_size: ts, u_offset, v_offset, tiles, tile_tris }
    }
}

/// Subsample offsets `(dx, dy)` inside `[0, 1)^2` for `supersample = 1` (1), `2` (4 RGSS), or `4` (16 stratified).
pub fn subsample_offsets(supersample: u32) -> &'static [[f64; 2]] {
    static SS1: [[f64; 2]; 1] = [[0.5, 0.5]];
    // Rotated Grid Supersampling (RGSS 4x): every row & column has distinct projections
    static SS2: [[f64; 2]; 4] = [
        [0.125, 0.625],
        [0.375, 0.125],
        [0.625, 0.875],
        [0.875, 0.375],
    ];
    static SS4: [[f64; 2]; 16] = [
        [0.0625, 0.5625], [0.3125, 0.0625], [0.5625, 0.8125], [0.8125, 0.3125],
        [0.1875, 0.3125], [0.4375, 0.8125], [0.6875, 0.0625], [0.9375, 0.5625],
        [0.1250, 0.9375], [0.3750, 0.4375], [0.6250, 0.6875], [0.8750, 0.1875],
        [0.2500, 0.1875], [0.5000, 0.6875], [0.7500, 0.4375], [0.9375, 0.9375],
    ];
    match supersample {
        1 => &SS1,
        4 => &SS4,
        _ => &SS2,
    }
}

/// Exact 2D barycentric coordinates of `(px, py)` wrt triangle `(a, b, c)`. Returns `None` if degenerate.
#[inline]
fn bary_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> Option<[f64; 3]> {
    let den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
    if den.abs() <= 1e-14 || !den.is_finite() {
        return None;
    }
    let inv = 1.0 / den;
    let w0 = ((b[1] - c[1]) * (p[0] - c[0]) + (c[0] - b[0]) * (p[1] - c[1])) * inv;
    let w1 = ((c[1] - a[1]) * (p[0] - c[0]) + (a[0] - c[0]) * (p[1] - c[1])) * inv;
    let w2 = 1.0 - w0 - w1;
    Some([w0, w1, w2])
}

/// Exact 2D Separating Axis Theorem test: does triangle `(a, b, c)` intersect axis-aligned texel `[x, x+1] x [y, y+1]`?
#[inline]
fn tri_overlaps_unit_texel(a: [f64; 2], b: [f64; 2], c: [f64; 2], x: f64, y: f64) -> bool {
    let min_x = a[0].min(b[0]).min(c[0]);
    let max_x = a[0].max(b[0]).max(c[0]);
    let min_y = a[1].min(b[1]).min(c[1]);
    let max_y = a[1].max(b[1]).max(c[1]);
    if max_x < x - 1e-9 || min_x > x + 1.0 + 1e-9 || max_y < y - 1e-9 || min_y > y + 1.0 + 1e-9 {
        return false;
    }
    let cx = x + 0.5;
    let cy = y + 0.5;
    let va = [a[0] - cx, a[1] - cy];
    let vb = [b[0] - cx, b[1] - cy];
    let vc = [c[0] - cx, c[1] - cy];
    for (p, q, r) in [(va, vb, vc), (vb, vc, va), (vc, va, vb)] {
        let ex = q[0] - p[0];
        let ey = q[1] - p[1];
        // Normal to edge `e`: `n = (-ey, ex)`
        let nx = -ey;
        let ny = ex;
        let len_sq = nx * nx + ny * ny;
        if len_sq <= 1e-24 {
            continue;
        }
        let proj_p = nx * p[0] + ny * p[1];
        let proj_r = nx * r[0] + ny * r[1];
        let (t_lo, t_hi) = if proj_p <= proj_r { (proj_p, proj_r) } else { (proj_r, proj_p) };
        let box_rad = 0.5 * (nx.abs() + ny.abs()) + 1e-9;
        if t_lo > box_rad || t_hi < -box_rad {
            return false;
        }
    }
    true
}

/// Closest point on 2D triangle `(a, b, c)` to `p`, returning `(dist2, clamped_bary)`.
#[inline]
fn closest_on_tri_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> (f64, [f64; 3]) {
    let ab = [b[0] - a[0], b[1] - a[1]];
    let ac = [c[0] - a[0], c[1] - a[1]];
    let ap = [p[0] - a[0], p[1] - a[1]];
    let d1 = ab[0] * ap[0] + ab[1] * ap[1];
    let d2 = ac[0] * ap[0] + ac[1] * ap[1];
    if d1 <= 0.0 && d2 <= 0.0 {
        let dx = p[0] - a[0];
        let dy = p[1] - a[1];
        return (dx * dx + dy * dy, [1.0, 0.0, 0.0]);
    }
    let bp = [p[0] - b[0], p[1] - b[1]];
    let d3 = ab[0] * bp[0] + ab[1] * bp[1];
    let d4 = ac[0] * bp[0] + ac[1] * bp[1];
    if d3 >= 0.0 && d4 <= d3 {
        let dx = p[0] - b[0];
        let dy = p[1] - b[1];
        return (dx * dx + dy * dy, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = if (d1 - d3).abs() > 1e-30 { (d1 / (d1 - d3)).clamp(0.0, 1.0) } else { 0.0 };
        let q = [a[0] + v * ab[0], a[1] + v * ab[1]];
        let dx = p[0] - q[0];
        let dy = p[1] - q[1];
        return (dx * dx + dy * dy, [1.0 - v, v, 0.0]);
    }
    let cp = [p[0] - c[0], p[1] - c[1]];
    let d5 = ab[0] * cp[0] + ab[1] * cp[1];
    let d6 = ac[0] * cp[0] + ac[1] * cp[1];
    if d6 >= 0.0 && d5 <= d6 {
        let dx = p[0] - c[0];
        let dy = p[1] - c[1];
        return (dx * dx + dy * dy, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = if (d2 - d6).abs() > 1e-30 { (d2 / (d2 - d6)).clamp(0.0, 1.0) } else { 0.0 };
        let q = [a[0] + w * ac[0], a[1] + w * ac[1]];
        let dx = p[0] - q[0];
        let dy = p[1] - q[1];
        return (dx * dx + dy * dy, [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let den = (d4 - d3) + (d5 - d6);
        let w = if den.abs() > 1e-30 { ((d4 - d3) / den).clamp(0.0, 1.0) } else { 0.0 };
        let bc = [c[0] - b[0], c[1] - b[1]];
        let q = [b[0] + w * bc[0], b[1] + w * bc[1]];
        let dx = p[0] - q[0];
        let dy = p[1] - q[1];
        return (dx * dx + dy * dy, [0.0, 1.0 - w, w]);
    }
    let denom = va + vb + vc;
    if denom.abs() <= 1e-30 {
        let dx = p[0] - a[0];
        let dy = p[1] - a[1];
        return (dx * dx + dy * dy, [1.0, 0.0, 0.0]);
    }
    let inv = 1.0 / denom;
    let v = (vb * inv).clamp(0.0, 1.0);
    let w = (vc * inv).clamp(0.0, 1.0);
    let u = (1.0 - v - w).max(0.0);
    (0.0, [u, v, w])
}

/// Rasterise one tile `[rect.x0, rect.x0 + rect.w) x [rect.y0, rect.y0 + rect.h)` deterministically.
/// FYM-BK7: bands of `RASTER_BAND_ROWS` tile rows are rasterised in parallel and concatenated in row order. Each
/// texel's result does not depend on the order the triangles are visited in (a subsample keeps the triangle with the
/// largest barycentric margin, ties to the smaller face id; the edge fallback the smallest distance, ties to the
/// smaller face id; coverage is an OR; the overlap count a per-texel count), so the bands give exactly the samples of
/// one whole-tile pass ([`rasterize_tile_reference`], the oracle).
pub fn rasterize_tile(
    low: &LowScene,
    tindex: &TileIndex,
    tile_id: usize,
    supersample: u32,
    conservative_edges: bool,
) -> TileRaster {
    use rayon::prelude::*;
    let rect = tindex.tiles[tile_id];
    let bands: Vec<(u32, u32)> = (0..rect.h.div_ceil(RASTER_BAND_ROWS))
        .map(|b| (rect.y0 + b * RASTER_BAND_ROWS, (rect.y0 + (b + 1) * RASTER_BAND_ROWS).min(rect.y0 + rect.h)))
        .collect();
    let parts: Vec<BandRaster> = bands
        .par_iter()
        .map(|&(y_lo, y_hi)| rasterize_rows(low, tindex, tile_id, supersample, conservative_edges, y_lo, y_hi))
        .collect();
    let mut uv_covered = Vec::with_capacity((rect.w * rect.h) as usize);
    let mut samples = Vec::with_capacity(parts.iter().map(|p| p.samples.len()).sum());
    let mut overlap_texels = 0usize;
    for p in parts {
        uv_covered.extend_from_slice(&p.uv_covered);
        samples.extend_from_slice(&p.samples);
        overlap_texels += p.overlap_texels;
    }
    TileRaster { rect, uv_covered, overlap_texels, samples }
}

/// FYM-BK7: tile rows per parallel band of [`rasterize_tile`].
const RASTER_BAND_ROWS: u32 = 16;

/// The whole tile in one pass (the pre-BK7 rasteriser; the oracle of [`rasterize_tile`]).
pub fn rasterize_tile_reference(
    low: &LowScene,
    tindex: &TileIndex,
    tile_id: usize,
    supersample: u32,
    conservative_edges: bool,
) -> TileRaster {
    let rect = tindex.tiles[tile_id];
    let p = rasterize_rows(low, tindex, tile_id, supersample, conservative_edges, rect.y0, rect.y0 + rect.h);
    TileRaster { rect, uv_covered: p.uv_covered, overlap_texels: p.overlap_texels, samples: p.samples }
}

/// Rows `[y_lo, y_hi)` of a tile: coverage of those rows, their UV-overlap count and their samples (row-major,
/// `local_texel` tile-local).
struct BandRaster {
    uv_covered: Vec<bool>,
    overlap_texels: usize,
    samples: Vec<RasterSample>,
}

fn rasterize_rows(
    low: &LowScene,
    tindex: &TileIndex,
    tile_id: usize,
    supersample: u32,
    conservative_edges: bool,
    y_lo: u32,
    y_hi: u32,
) -> BandRaster {
    let rect = tindex.tiles[tile_id];
    let band_h = y_hi - y_lo;
    let n_tex = (rect.w * band_h) as usize;
    let offs = subsample_offsets(supersample);
    let n_sub = offs.len();
    let s = tindex.size as f64;

    // Per subsample slot `(local_texel * n_sub + sub_idx)`: `(best_min_bary, low_face, bary)`
    let mut sub_face = vec![u32::MAX; n_tex * n_sub];
    let mut sub_margin = vec![f32::NEG_INFINITY; n_tex * n_sub];
    let mut sub_bary = vec![[0.0f32; 3]; n_tex * n_sub];

    // Per texel: strict interior count (for UV overlap detection) and conservative edge fallback `(best_dist2, face, bary)`
    let mut strict_count = vec![0u8; n_tex];
    let mut uv_covered = vec![false; n_tex];
    let mut edge_face = vec![u32::MAX; n_tex];
    let mut edge_dist2 = vec![f32::INFINITY; n_tex];
    let mut edge_bary = vec![[0.0f32; 3]; n_tex];

    for &f_u32 in &tindex.tile_tris[tile_id] {
        let f = f_u32 as usize;
        let u0 = low.corner_uvs[3 * f];
        let u1 = low.corner_uvs[3 * f + 1];
        let u2 = low.corner_uvs[3 * f + 2];
        let a = [(u0[0] as f64 - tindex.u_offset) * s, (u0[1] as f64 - tindex.v_offset) * s];
        let b = [(u1[0] as f64 - tindex.u_offset) * s, (u1[1] as f64 - tindex.v_offset) * s];
        let c = [(u2[0] as f64 - tindex.u_offset) * s, (u2[1] as f64 - tindex.v_offset) * s];

        let min_x = a[0].min(b[0]).min(c[0]).floor().max(rect.x0 as f64) as u32;
        let max_x = (a[0].max(b[0]).max(c[0]).ceil() as i64).min((rect.x0 + rect.w) as i64 - 1);
        let min_y = a[1].min(b[1]).min(c[1]).floor().max(y_lo as f64) as u32;
        let max_y = (a[1].max(b[1]).max(c[1]).ceil() as i64).min(y_hi as i64 - 1);
        if max_x < min_x as i64 || max_y < min_y as i64 {
            continue;
        }
        let max_x = max_x as u32;
        let max_y = max_y as u32;

        // Check if triangle is non-degenerate in UV space
        let uv_non_degen = bary_2d([a[0], a[1]], a, b, c).is_some();

        for gy in min_y..=max_y {
            let ly = gy - y_lo;
            for gx in min_x..=max_x {
                let lx = gx - rect.x0;
                let ltex = (ly * rect.w + lx) as usize;
                let fx = gx as f64;
                let fy = gy as f64;

                // Center check for `uv_covered` & `strict_count` (matches `_blender_bake.py` overlap convention)
                if uv_non_degen {
                    if let Some(cb) = bary_2d([fx + 0.5, fy + 0.5], a, b, c) {
                        if cb[0] >= -1e-9 && cb[1] >= -1e-9 && cb[2] >= -1e-9 {
                            uv_covered[ltex] = true;
                        }
                        if cb[0] > 1e-5 && cb[1] > 1e-5 && cb[2] > 1e-5 {
                            strict_count[ltex] = strict_count[ltex].saturating_add(1);
                        }
                    }
                }

                let mut any_sub_in_tri = false;
                if uv_non_degen {
                    for (si, off) in offs.iter().enumerate() {
                        if let Some(sb) = bary_2d([fx + off[0], fy + off[1]], a, b, c) {
                            let m = sb[0].min(sb[1]).min(sb[2]);
                            if m >= -1e-7 {
                                any_sub_in_tri = true;
                                let slot = ltex * n_sub + si;
                                let mf = m as f32;
                                let better = sub_face[slot] == u32::MAX
                                    || mf > sub_margin[slot]
                                    || (mf == sub_margin[slot] && f_u32 < sub_face[slot]);
                                if better {
                                    let w0 = sb[0].clamp(0.0, 1.0);
                                    let w1 = sb[1].clamp(0.0, 1.0);
                                    let w2 = sb[2].clamp(0.0, 1.0);
                                    let sum = (w0 + w1 + w2).max(1e-12);
                                    sub_face[slot] = f_u32;
                                    sub_margin[slot] = mf;
                                    sub_bary[slot] = [(w0 / sum) as f32, (w1 / sum) as f32, (w2 / sum) as f32];
                                }
                            }
                        }
                    }
                }

                if any_sub_in_tri {
                    uv_covered[ltex] = true;
                } else if conservative_edges && tri_overlaps_unit_texel(a, b, c, fx, fy) {
                    uv_covered[ltex] = true;
                    let (d2, cb) = closest_on_tri_2d([fx + 0.5, fy + 0.5], a, b, c);
                    let d2f = d2 as f32;
                    let better = edge_face[ltex] == u32::MAX
                        || d2f < edge_dist2[ltex]
                        || (d2f == edge_dist2[ltex] && f_u32 < edge_face[ltex]);
                    if better {
                        edge_face[ltex] = f_u32;
                        edge_dist2[ltex] = d2f;
                        edge_bary[ltex] = [cb[0] as f32, cb[1] as f32, cb[2] as f32];
                    }
                }
            }
        }
    }

    let overlap_texels = strict_count.iter().filter(|&&c| c >= 2).count();
    let mut samples = Vec::new();
    for ly in 0..band_h {
        let gy = y_lo + ly;
        // tile-local texel id of the sample (the band arrays are indexed by `ltex`)
        let tile_tex = (gy - rect.y0) * rect.w;
        for lx in 0..rect.w {
            let gx = rect.x0 + lx;
            let ltex = (ly * rect.w + lx) as usize;
            let mut emitted = false;
            for si in 0..n_sub {
                let slot = ltex * n_sub + si;
                let face = sub_face[slot];
                if face != u32::MAX {
                    let b = sub_bary[slot];
                    let w0 = b[0] as f64;
                    let w1 = b[1] as f64;
                    let w2 = (1.0 - w0 - w1).max(0.0);
                    let sum = w0 + w1 + w2;
                    samples.push(RasterSample {
                        local_texel: tile_tex + lx,
                        gx,
                        gy,
                        sub_idx: si as u8,
                        low_face: face,
                        bary: [w0 / sum, w1 / sum, w2 / sum],
                    });
                    emitted = true;
                }
            }
            if !emitted && edge_face[ltex] != u32::MAX {
                let b = edge_bary[ltex];
                let w0 = b[0] as f64;
                let w1 = b[1] as f64;
                let w2 = (1.0 - w0 - w1).max(0.0);
                let sum = (w0 + w1 + w2).max(1e-12);
                samples.push(RasterSample {
                    local_texel: tile_tex + lx,
                    gx,
                    gy,
                    sub_idx: 0,
                    low_face: edge_face[ltex],
                    bary: [w0 / sum, w1 / sum, w2 / sum],
                });
            }
        }
    }

    BandRaster { uv_covered, overlap_texels, samples }
}
