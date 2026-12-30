//! Deterministic mip-safe gutter dilation and miss-fill on float32 `V-up` maps.
//!
//! Uses the exact 8-neighbour priority order of `scripts/bake/bake_mem.py` (`(-1,0), (1,0), (0,-1), (0,1),
//! (-1,-1), (-1,1), (1,-1), (1,1)` in `(dy, dx)`), reading only from each round's initial `filled` mask.

/// 8-neighbour `(dy, dx)` offsets in `V-up` coordinates (row 0 = bottom).
const OFFS: [(i32, i32); 8] = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (-1, 1),
    (1, -1),
    (1, 1),
];

/// Deterministic row-major mean of all hit texels (`None` when `hit` has zero `true` entries).
pub fn mean_of_hits(data: &[f32], hit: &[bool], channels: usize) -> Option<[f32; 4]> {
    let mut acc = [0.0f64; 4];
    let mut count = 0usize;
    for (i, &h) in hit.iter().enumerate() {
        if h {
            count += 1;
            let base = i * channels;
            for c in 0..channels {
                acc[c] += data[base + c] as f64;
            }
        }
    }
    if count == 0 {
        return None;
    }
    let inv = 1.0 / (count as f64);
    Some([
        (acc[0] * inv) as f32,
        (acc[1] * inv) as f32,
        (acc[2] * inv) as f32,
        (acc[3] * inv) as f32,
    ])
}

/// Fill every `!hit[i]` texel with `fill[0..channels]`.
pub fn fill_misses(data: &mut [f32], hit: &[bool], channels: usize, fill: &[f32]) {
    for (i, &h) in hit.iter().enumerate() {
        if !h {
            let base = i * channels;
            data[base..base + channels].copy_from_slice(&fill[..channels]);
        }
    }
}

/// Propagate `hit` texels outward by `margin_px` rounds of deterministic 8-neighbour dilation in place on `data`
/// (`height * width * channels`, row 0 = bottom). Returns `gutter_texels_added`.
pub fn dilate_gutter(
    data: &mut [f32],
    hit: &[bool],
    width: u32,
    height: u32,
    channels: usize,
    margin_px: u32,
) -> usize {
    dilate_gutter_par(data, hit, width, height, channels, margin_px)
}

/// FYM-BK7f: linear `(destination, source)` texel indices of the gather write `(row yd, column xd, offset OFFS[k])`,
/// in `usize` (a row-major index of a `width x height` map can exceed `u32::MAX` long before `width` or `height` do,
/// e.g. 65536 x 65537; GPT-BK7r). The caller has checked that the source lies inside the map.
#[inline]
fn gather_index(yd: usize, xd: usize, k: u8, w: usize) -> (usize, usize) {
    let (dy, dx) = OFFS[k as usize];
    let ys = (yd as isize + dy as isize) as usize;
    let xs = (xd as isize + dx as isize) as usize;
    (yd * w + xd, ys * w + xs)
}

/// FYM-BK7: [`dilate_gutter`] as a row-parallel gather, byte-identical to the scalar reference
/// [`dilate_gutter_reference`] (the oracle; tested on random masks). Per round, an unfilled texel takes the value of
/// the FIRST offset in `OFFS` order whose source texel was filled at the round's start: exactly what the reference's
/// offset-major scatter writes (a texel is written once per round, by the first offset that reaches it, and every
/// source is a texel filled at the round's start, whose value no write of the round touches). Rows are gathered in
/// parallel into per-row `(column, offset slot)` lists (no linear index is stored, so none is narrowed) and applied in
/// row order.
fn dilate_gutter_par(
    data: &mut [f32],
    hit: &[bool],
    width: u32,
    height: u32,
    channels: usize,
    margin_px: u32,
) -> usize {
    use rayon::prelude::*;
    let w = width as usize;
    let h = height as usize;
    if margin_px == 0 || w == 0 || h == 0 {
        return 0;
    }
    let mut filled: Vec<u8> = hit.iter().map(|&b| u8::from(b)).collect();
    let mut added = 0usize;
    for _ in 0..margin_px {
        crate::progress::checkpoint();
        let fl = &filled;
        let writes: Vec<Vec<(u32, u8)>> = (0..h)
            .into_par_iter()
            .map(|yd| {
                let mut out = Vec::new();
                let row = &fl[yd * w..(yd + 1) * w];
                if !row.contains(&0) {
                    return out;
                }
                for (xd, &f) in row.iter().enumerate() {
                    if f != 0 {
                        continue;
                    }
                    for (k, &(dy, dx)) in OFFS.iter().enumerate() {
                        let ys = yd as i64 + dy as i64;
                        let xs = xd as i64 + dx as i64;
                        if ys < 0 || xs < 0 || ys >= h as i64 || xs >= w as i64 {
                            continue;
                        }
                        let src = (ys as usize) * w + xs as usize;
                        if fl[src] != 0 {
                            // `xd < width <= u32::MAX`: lossless
                            out.push((xd as u32, k as u8));
                            break;
                        }
                    }
                }
                out
            })
            .collect();
        let n_new: usize = writes.iter().map(Vec::len).sum();
        if n_new == 0 {
            break;
        }
        for (yd, row) in writes.iter().enumerate() {
            for &(xd, k) in row {
                let (dst, src) = gather_index(yd, xd as usize, k, w);
                let (db, sb) = (dst * channels, src * channels);
                data.copy_within(sb..sb + channels, db);
            }
        }
        for (yd, row) in writes.iter().enumerate() {
            for &(xd, k) in row {
                filled[gather_index(yd, xd as usize, k, w).0] = 1;
            }
        }
        added += n_new;
    }
    added
}

/// The scalar offset-major scatter dilation (the reference / oracle of [`dilate_gutter_par`]; the production path
/// until FYM-BK7).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn dilate_gutter_reference(
    data: &mut [f32],
    hit: &[bool],
    width: u32,
    height: u32,
    channels: usize,
    margin_px: u32,
) -> usize {
    let w = width as usize;
    let h = height as usize;
    if margin_px == 0 || w == 0 || h == 0 {
        return 0;
    }
    let mut filled: Vec<u8> = hit.iter().map(|&b| u8::from(b)).collect();
    let mut next_filled = filled.clone();
    let mut added = 0usize;

    for _ in 0..margin_px {
        crate::progress::checkpoint();
        let mut any_new = false;
        for &(dy, dx) in &OFFS {
            let ys0 = dy.max(0) as usize;
            let ys1 = ((h as i32) + dy.min(0)).max(0) as usize;
            let xs0 = dx.max(0) as usize;
            let xs1 = ((w as i32) + dx.min(0)).max(0) as usize;
            if ys0 >= ys1 || xs0 >= xs1 {
                continue;
            }
            for ys in ys0..ys1 {
                let yd = ((ys as i32) - dy) as usize;
                let src_row = ys * w;
                let dst_row = yd * w;
                for xs in xs0..xs1 {
                    let xd = ((xs as i32) - dx) as usize;
                    let dst_i = dst_row + xd;
                    let src_i = src_row + xs;
                    if next_filled[dst_i] == 0 && filled[src_i] != 0 {
                        next_filled[dst_i] = 1;
                        any_new = true;
                        added += 1;
                        let sb = src_i * channels;
                        let db = dst_i * channels;
                        for c in 0..channels {
                            data[db + c] = data[sb + c];
                        }
                    }
                }
            }
        }
        if !any_new {
            break;
        }
        filled.copy_from_slice(&next_filled);
    }
    added
}

#[cfg(test)]
mod tests {
    use super::*;

    // FYM-BK7: the parallel gather dilation is byte-identical to the scalar reference on random masks, sizes,
    // channel counts and margins, at 1 and 4 rayon threads.
    #[test]
    fn bk7_parallel_dilation_matches_reference_bytes() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for case in 0..24u32 {
            let w = 1 + (rnd() % 97) as u32;
            let h = 1 + (rnd() % 89) as u32;
            let ch = [1usize, 3, 4][case as usize % 3];
            let margin = (rnd() % 20) as u32;
            let density = 1 + rnd() % 40;
            let n = (w * h) as usize;
            let hit: Vec<bool> = (0..n).map(|_| rnd() % 100 < density).collect();
            let data: Vec<f32> = (0..n * ch).map(|_| (rnd() % 100_000) as f32 / 7.0).collect();
            let mut a = data.clone();
            let na = dilate_gutter_reference(&mut a, &hit, w, h, ch, margin);
            for threads in [1usize, 4] {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                let mut b = data.clone();
                let nb = pool.install(|| dilate_gutter_par(&mut b, &hit, w, h, ch, margin));
                assert_eq!(na, nb, "case {case} ({w}x{h}x{ch}, m {margin}) added, {threads} threads");
                let (ab, bb): (Vec<u32>, Vec<u32>) =
                    (a.iter().map(|v| v.to_bits()).collect(), b.iter().map(|v| v.to_bits()).collect());
                assert!(ab == bb, "case {case} ({w}x{h}x{ch}, m {margin}) bytes differ, {threads} threads");
            }
        }
    }

    // FYM-BK7f (GPT-BK7r): the gather's linear indices are not narrowed to u32. 65536 x 65537 (one channel): the
    // texel (row 65536, column 0) has the row-major index 2^32 and is filled from (65535, 0) through offset 0
    // `(-1, 0)`; (65536, 1) from (65536, 0) through offset 2 `(0, -1)`; the last texel below 2^32, (65535, 65535),
    // from (65536, 65535) through offset 1 `(1, 0)`. No map of that size is allocated.
    #[test]
    fn bk7f_gather_index_is_not_narrowed_past_u32() {
        let w = 65536usize;
        assert_eq!(gather_index(65536, 0, 0, w), (1usize << 32, 65535 * 65536));
        assert_eq!(gather_index(65536, 1, 2, w), ((1usize << 32) + 1, 1usize << 32));
        assert_eq!(gather_index(65535, 65535, 1, w), ((1usize << 32) - 1, (1usize << 32) + 65535));
        // small maps: the same indices as the scalar reference's `dst_row + xd` / `src_row + xs`
        assert_eq!(gather_index(3, 4, 7, 10), (34, 45));
        assert_eq!(gather_index(1, 1, 4, 10), (11, 0));
    }

    // FYM-STR2 (AUD2c screen survivor B3, `dilate_gutter` rounds): `margin_px` rounds of 8-neighbour dilation grow a
    // single hit texel into a (2 m + 1)^2 square: m = 2 fills the 5 x 5 square (24 added), the ring at 3 stays empty.
    #[test]
    fn str2_gutter_dilation_runs_margin_px_rounds() {
        let (w, h) = (9u32, 9u32);
        let c = 4 * 9 + 4;
        let mut hit = vec![false; 81];
        hit[c] = true;
        let mut data = vec![0.0f32; 81];
        data[c] = 7.0;
        assert_eq!(dilate_gutter(&mut data, &hit, w, h, 1, 2), 24);
        for y in 0..9i32 {
            for x in 0..9i32 {
                let ring = (x - 4).abs().max((y - 4).abs());
                let want = if ring <= 2 { 7.0 } else { 0.0 };
                assert_eq!(data[(y * 9 + x) as usize], want, "texel ({x}, {y}) at ring {ring}");
            }
        }
    }
}
