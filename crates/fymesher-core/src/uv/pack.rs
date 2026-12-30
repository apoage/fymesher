//! Stage 3: packing.
//!
//! - Orientation: each chart is rotated to its minimum-area bounding rectangle (rotating calipers over the convex
//!   hull, Freeman and Shapira 1975 "Determining the minimum-area encasing rectangle for an arbitrary closed curve";
//!   hull by Andrew's monotone chain 1979), longer side along U.
//! - Placement: xatlas' bitmap packer (MIT): every chart is rasterised conservatively into a texel bitmap (a texel
//!   is set when the closed triangle meets the closed texel square; exact scanline coverage), dilated by `margin` texels, and placed at the
//!   first free position in row-major order (lowest row, then lowest column) of each tried quarter turn
//!   (`PackParams::rotations`, default 4); the turn with the lowest (bottom, row, column) wins. Charts go in
//!   decreasing order of their rectangle area by default. A placement only tests the dilated chart against the
//!   undilated atlas, so two charts are at least `margin` texels apart.
//! - Scale: the texels-per-unit search of farthing's `parameterize` (MIT-0): start where the charts would fill 70 %
//!   of the square (capped by the longest chart side), then adjust the scale heuristically for at most 12 tries,
//!   keeping the largest sampled scale that fits `size x size`. If none fits, up to 40 further tries shrink the scale
//!   until the first fit. The result is not proven to be the largest fitting scale; the search can return None.
//!   (When every chart is a point, one try is made at scale 1.)
//!
//! FYM-UV2 additions: four rotations (0 / 90 / 180 / 270 degrees, `PackParams::rotations`), the xatlas chart order
//! (height, then area; Lévy et al. 2002 'Tetris' packing is the classical reference for that order), and an exact
//! pruning for speed: every atlas row keeps its longest free run, and a row band whose longest free run is shorter
//! than the chart's widest run in that row is skipped without testing columns (the placement found is the same).
//!
//! Deterministic: no hashing. Inside `pack_at`, the (chart, rotation) masks of a scale try are built up front in
//! parallel (FYM-UV8b) and the `rotations` candidates of ONE chart are searched in parallel on the current rayon pool
//! (FYM-UV8 / GLM-UV9rot), then reduced in rotation order, so the result does not depend on which search finishes
//! first. Placement, scale tries and the fallback loop stay sequential; the atlas is only written between charts.

use super::param::P2;
use rayon::prelude::*;

#[cfg(test)]
std::thread_local! {
    pub(crate) static PACK_TEST_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// FYM-INT313: bit-run scan steps of `Atlas::next_band_clear_run`, on the invoking thread.
    pub(crate) static PACK_TEST_SCANS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Test switch: run `pack_at` / `pack` through the serial reference (`pack_at_serial`) instead of the rotation search.
    pub(crate) static PACK_SERIAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Completed collections on the invoking thread: (parallel arm, effective rotations, slots before flattening).
    pub(super) static ROT_TRACE: std::cell::RefCell<Option<Vec<(bool, u8, usize)>>> = const { std::cell::RefCell::new(None) };
}

/// Packer parameters (FYM-UV2).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PackParams {
    /// quarter turns tried per chart, counted from 0 degrees (the packer clamps to 1..=4): 1 = unturned only,
    /// 2 = 0 / 90 (UV1), 3 = also 180, 4 = also 270. `UvParams` validation accepts only 2 or 4; upright
    /// orientation uses 1 internally.
    pub rotations: u8,
    /// chart order: false = rectangle area (UV1), true = height then area (xatlas)
    pub order_by_height: bool,
}

impl Default for PackParams {
    fn default() -> Self {
        PackParams { rotations: 4, order_by_height: false }
    }
}

/// A chart ready for packing: its triangles in chart coordinates (already rotated, min corner at the origin).
pub(crate) struct PackChart {
    pub tris: Vec<[P2; 3]>,
    pub ext: P2,
}

/// Convex hull (counter-clockwise, no collinear points).
fn hull(pts: &[P2]) -> Vec<P2> {
    let mut p: Vec<P2> = pts.to_vec();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    p.dedup();
    if p.len() < 3 {
        return p;
    }
    let cr = |o: P2, a: P2, b: P2| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    let mut h: Vec<P2> = Vec::with_capacity(2 * p.len());
    for &q in &p {
        while h.len() >= 2 && cr(h[h.len() - 2], h[h.len() - 1], q) <= 0.0 {
            h.pop();
        }
        h.push(q);
    }
    let lo = h.len() + 1;
    for &q in p.iter().rev().skip(1) {
        while h.len() >= lo && cr(h[h.len() - 2], h[h.len() - 1], q) <= 0.0 {
            h.pop();
        }
        h.push(q);
    }
    h.pop();
    h
}

/// Rotation (cos, sin) that makes the minimum-area rectangle axis-aligned with its longer side along U.
pub(crate) fn min_area_rotation(pts: &[P2]) -> (f64, f64) {
    let h = hull(pts);
    if h.len() < 3 {
        if h.len() == 2 {
            let d = [h[1][0] - h[0][0], h[1][1] - h[0][1]];
            let l = (d[0] * d[0] + d[1] * d[1]).sqrt();
            if l > 0.0 {
                return (d[0] / l, -d[1] / l);
            }
        }
        return (1.0, 0.0);
    }
    let mut best = (f64::INFINITY, 1.0, 0.0);
    for i in 0..h.len() {
        let (a, b) = (h[i], h[(i + 1) % h.len()]);
        let d = [b[0] - a[0], b[1] - a[1]];
        let l = (d[0] * d[0] + d[1] * d[1]).sqrt();
        if l <= 0.0 {
            continue;
        }
        // rotate by -angle(d): (c, s) = (dx, -dy) / l
        let (c, s) = (d[0] / l, -d[1] / l);
        let (mut x0, mut x1, mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for p in &h {
            let x = c * p[0] - s * p[1];
            let y = s * p[0] + c * p[1];
            x0 = x0.min(x);
            x1 = x1.max(x);
            y0 = y0.min(y);
            y1 = y1.max(y);
        }
        let area = (x1 - x0) * (y1 - y0);
        // strictly smaller (relative tolerance) keeps the first edge on ties: deterministic
        if area < best.0 * (1.0 - 1e-9) {
            let (c, s) = if (y1 - y0) > (x1 - x0) {
                // turn a further 90 degrees so the longer side runs along U
                (-s, c)
            } else {
                (c, s)
            };
            best = (area, c, s);
        }
    }
    (best.1, best.2)
}

/// x-extent of the closed triangle inside the closed slab y0 <= y <= y0 + 1 (None when they do not meet). A texel
/// [x, x+1] x [y0, y0+1] meets the triangle exactly when [x, x+1] meets this extent (the slice is convex and spans
/// the slab's height only where it exists, and every cell spans the whole slab).
fn slab_extent(t: &[P2; 3], y0: f64) -> Option<(f64, f64)> {
    let y1 = y0 + 1.0;
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut take = |x: f64| {
        lo = lo.min(x);
        hi = hi.max(x);
    };
    for k in 0..3 {
        let (p, q) = (t[k], t[(k + 1) % 3]);
        if (y0..=y1).contains(&p[1]) {
            take(p[0]);
        }
        let (ya, yb) = (p[1].min(q[1]), p[1].max(q[1]));
        for yy in [y0, y1] {
            if ya < yy && yy < yb {
                let u = (yy - p[1]) / (q[1] - p[1]);
                take(p[0] + u * (q[0] - p[0]));
            }
        }
    }
    (lo <= hi).then_some((lo, hi))
}

/// Bitmap of a chart: rows of [x_lo, x_hi) runs, covering cells (texel units, origin at the bitmap corner).
struct Mask {
    w: usize,
    h: usize,
    /// per row: occupied columns as a sorted list of half-open runs
    rows: Vec<Vec<(usize, usize)>>,
}

fn merge_runs(mut r: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    r.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(r.len());
    for (a, b) in r {
        match out.last_mut() {
            Some(l) if a <= l.1 => l.1 = l.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// Rasterise at `s` texels per unit with the chart offset by `margin` texels; returns (exact cover, dilated cover).
/// Cover = every texel the closed triangle meets (scanline over texel rows); dilation = Chebyshev by `margin`.
/// Chart coordinates turned by `rot` x 90 degrees (counter-clockwise), min corner kept at the origin.
pub(crate) fn turn(c: &PackChart, p: P2, rot: u8) -> (f64, f64) {
    match rot & 3 {
        0 => (p[0], p[1]),
        1 => (c.ext[1] - p[1], p[0]),
        2 => (c.ext[0] - p[0], c.ext[1] - p[1]),
        _ => (p[1], c.ext[0] - p[0]),
    }
}

fn rasterise(c: &PackChart, s: f64, margin: usize, rot: u8) -> (Mask, Mask) {
    let (ex, ey) = if rot & 1 == 1 { (c.ext[1], c.ext[0]) } else { (c.ext[0], c.ext[1]) };
    let w = (ex * s).ceil() as usize + 2 * margin + 1;
    let h = (ey * s).ceil() as usize + 2 * margin + 1;
    let m = margin as f64;
    let mut rows: Vec<Vec<(usize, usize)>> = vec![Vec::new(); h];
    for t in &c.tris {
        let q: [P2; 3] = t.map(|p| {
            let (x, y) = turn(c, p, rot);
            [x * s + m, y * s + m]
        });
        let ymin = q.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
        let ymax = q.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
        let r0 = (ymin.floor().max(0.0) as usize).min(h - 1);
        let r1 = (ymax.floor().max(0.0) as usize).min(h - 1);
        // a texel row also meets the triangle when the triangle only touches its lower edge (y = row exactly)
        let r0 = if r0 > 0 && ymin == ymin.floor() { r0 - 1 } else { r0 };
        for (r, row) in rows.iter_mut().enumerate().take(r1 + 1).skip(r0) {
            if let Some((lo, hi)) = slab_extent(&q, r as f64) {
                let a = (lo.floor().max(0.0) as usize).min(w - 1);
                let a = if a > 0 && lo == lo.floor() { a - 1 } else { a };
                let b = (hi.floor().max(0.0) as usize).min(w - 1);
                row.push((a, b + 1));
            }
        }
    }
    let rows: Vec<Vec<(usize, usize)>> = rows.into_iter().map(merge_runs).collect();
    let dil_rows: Vec<Vec<(usize, usize)>> = if margin == 0 {
        rows.clone()
    } else {
        let hd: Vec<Vec<(usize, usize)>> =
            rows.iter().map(|r| merge_runs(r.iter().map(|&(a, b)| (a.saturating_sub(margin), (b + margin).min(w))).collect())).collect();
        (0..h)
            .map(|y| {
                let (a, b) = (y.saturating_sub(margin), (y + margin).min(h - 1));
                merge_runs(hd[a..=b].iter().flatten().copied().collect())
            })
            .collect()
    };
    (Mask { w, h, rows }, Mask { w, h, rows: dil_rows })
}

fn row_first_set(row: &[u64], a: usize, b: usize) -> Option<usize> {
    let mut x = a;
    while x < b {
        let wi = x / 64;
        let bit = x % 64;
        let word = row[wi] >> bit;
        if word != 0 {
            let p = x + word.trailing_zeros() as usize;
            return (p < b).then_some(p);
        }
        x = (wi + 1) * 64;
    }
    None
}

fn row_first_clear(row: &[u64], x: usize) -> usize {
    let mut x = x;
    loop {
        let wi = x / 64;
        if wi >= row.len() {
            return x;
        }
        let word = !row[wi] >> (x % 64);
        if word != 0 {
            return x + word.trailing_zeros() as usize;
        }
        x = (wi + 1) * 64;
    }
}

fn row_longest_clear(row: &[u64], width: usize) -> usize {
    let (mut x, mut best) = (0usize, 0usize);
    while x < width {
        let a = row_first_clear(row, x);
        if a >= width {
            break;
        }
        let b = row_first_set(row, a, width).unwrap_or(width);
        best = best.max(b - a);
        x = b;
    }
    best
}

fn row_set_range(row: &mut [u64], a: usize, b: usize) {
    if a >= b {
        return;
    }
    let (w0, w1) = (a / 64, (b - 1) / 64);
    let m0 = !0u64 << (a % 64);
    let m1 = !0u64 >> (63 - ((b - 1) % 64));
    if w0 == w1 {
        row[w0] |= m0 & m1;
    } else {
        row[w0] |= m0;
        for w in &mut row[w0 + 1..w1] {
            *w = !0u64;
        }
        row[w1] |= m1;
    }
}

/// Power-of-two max-segment-tree over multi-row band free-run lengths (exact `O(log H)` row skipping).
struct MaxTree {
    cap: usize,
    empty_val: usize,
    tree: Vec<usize>,
}

impl MaxTree {
    fn new(empty_val: usize) -> MaxTree {
        let cap = 64usize;
        MaxTree { cap, empty_val, tree: vec![empty_val; 2 * cap] }
    }

    fn ensure_cap(&mut self, min_leaves: usize) {
        if min_leaves <= self.cap {
            return;
        }
        let mut ncap = self.cap;
        while ncap < min_leaves {
            ncap *= 2;
        }
        let mut nt = vec![self.empty_val; 2 * ncap];
        nt[ncap..ncap + self.cap].copy_from_slice(&self.tree[self.cap..2 * self.cap]);
        for i in (1..ncap).rev() {
            nt[i] = nt[2 * i].max(nt[2 * i + 1]);
        }
        self.cap = ncap;
        self.tree = nt;
    }

    fn set(&mut self, idx: usize, val: usize) {
        self.ensure_cap(idx + 2);
        let mut p = self.cap + idx;
        self.tree[p] = val;
        p >>= 1;
        while p >= 1 {
            let v = self.tree[2 * p].max(self.tree[2 * p + 1]);
            if self.tree[p] == v {
                break;
            }
            self.tree[p] = v;
            p >>= 1;
        }
    }

    fn first_at_least(&self, start: usize, need: usize) -> usize {
        if start + 1 >= self.cap {
            return start;
        }
        let mut p = self.cap + start;
        if self.tree[p] >= need {
            return start;
        }
        while p > 1 {
            if p & 1 == 0 && self.tree[p + 1] >= need {
                let mut q = p + 1;
                while q < self.cap {
                    q = if self.tree[2 * q] >= need { 2 * q } else { 2 * q + 1 };
                }
                return q - self.cap;
            }
            p >>= 1;
        }
        self.cap
    }
}

/// Atlas occupancy, one bitset row per texel row plus exact `(margin + 1)`-row bitwise-OR bands (`band_or`) and a
/// max-segment-tree so full bands are skipped in `O(log H)` without changing any placement.
struct Atlas {
    words: usize,
    width: usize,
    win: usize,
    rows: Vec<Vec<u64>>,
    /// longest free run of every single row (rows past the end are empty: `width`)
    maxrun: Vec<usize>,
    /// bitwise OR of `win = margin + 1` consecutive rows starting at `y`
    band_or: Vec<Vec<u64>>,
    band_tree: MaxTree,
}

impl Atlas {
    fn new(w: usize, margin: usize) -> Atlas {
        Atlas {
            words: w.div_ceil(64),
            width: w,
            win: margin + 1,
            rows: Vec::new(),
            maxrun: Vec::new(),
            band_or: Vec::new(),
            band_tree: MaxTree::new(w),
        }
    }

    fn maxrun_at(&self, y: usize) -> usize {
        self.maxrun.get(y).copied().unwrap_or(self.width)
    }

    fn first_band_at_least(&self, y: usize, need: usize) -> usize {
        if y >= self.rows.len() {
            return y;
        }
        self.band_tree.first_at_least(y, need)
    }

    fn next_band_clear_run(&self, by: usize, p_min: usize, p_max: usize, len: usize) -> Option<usize> {
        if p_min > p_max {
            return None;
        }
        let Some(row) = self.band_or.get(by) else {
            return Some(p_min);
        };
        let mut p = p_min;
        while p <= p_max {
            #[cfg(test)]
            PACK_TEST_SCANS.with(|c| c.set(c.get() + 1));
            match row_first_set(row, p, p + len) {
                None => return Some(p),
                Some(c) => p = row_first_clear(row, c),
            }
        }
        None
    }

    fn place_exact(&mut self, y: usize, x: usize, exact: &Mask) {
        let mut lo_band = usize::MAX;
        let mut hi_band = 0usize;
        for (r, runs) in exact.rows.iter().enumerate() {
            if runs.is_empty() {
                continue;
            }
            let ry = y + r;
            while self.rows.len() <= ry {
                self.rows.push(vec![0u64; self.words]);
                self.maxrun.push(self.width);
                self.band_or.push(vec![0u64; self.words]);
            }
            for &(a, b) in runs {
                row_set_range(&mut self.rows[ry], x + a, x + b);
            }
            self.maxrun[ry] = row_longest_clear(&self.rows[ry], self.width);
            let b0 = ry.saturating_sub(self.win - 1);
            for band_row in &mut self.band_or[b0..=ry] {
                for &(a, b) in runs {
                    row_set_range(band_row, x + a, x + b);
                }
            }
            lo_band = lo_band.min(b0);
            hi_band = hi_band.max(ry);
        }
        if lo_band <= hi_band {
            for by in lo_band..=hi_band {
                let mr = row_longest_clear(&self.band_or[by], self.width);
                self.band_tree.set(by, mr);
            }
        }
    }

    /// None when the mask fits at (x, y); else the next column worth trying on this row (`self.width` if none fits).
    fn test(&self, m: &Mask, r_order: &[usize], x: usize, y: usize) -> Option<usize> {
        #[cfg(test)]
        PACK_TEST_CALLS.with(|c| c.set(c.get() + 1));
        let max_x = self.width - m.w;
        for &r in r_order {
            let Some(row) = self.rows.get(y + r) else { continue };
            for &(a, b) in &m.rows[r] {
                if let Some(c) = row_first_set(row, x + a, x + b) {
                    let mut p = row_first_clear(row, c);
                    let len = b - a;
                    let p_max = max_x + a;
                    while p <= p_max {
                        match row_first_set(row, p, p + len) {
                            None => return Some(p - a),
                            Some(c2) => p = row_first_clear(row, c2),
                        }
                    }
                    return Some(self.width);
                }
            }
        }
        None
    }
}

/// Intersection `[ca, cb)` of overlapping runs across `win` consecutive rows `rs..rs + win` of `dil`.
fn intersect_window(dil: &Mask, rs: usize, win: usize) -> Option<(usize, usize, usize)> {
    let &(mut ca, mut cb) = dil.rows[rs].iter().max_by_key(|&&(a, b)| b - a)?;
    if cb <= ca {
        return None;
    }
    for row in &dil.rows[rs + 1..rs + win] {
        let &(ra, rb) = row
            .iter()
            .filter(|&&(a, b)| a < cb && ca < b)
            .max_by_key(|&&(a, b)| b.min(cb) - a.max(ca))?;
        ca = ca.max(ra);
        cb = cb.min(rb);
        if cb <= ca {
            return None;
        }
    }
    Some((rs, ca, cb))
}

/// Up to four `win`-row windows spanning `0..dil.h` (widest first) for exact multi-row band pruning.
fn core_windows(dil: &Mask, win: usize) -> Vec<(usize, usize, usize)> {
    if dil.h < win {
        return Vec::new();
    }
    let span = dil.h - win;
    let mut starts = [0, span / 3, (2 * span) / 3, span];
    starts.sort_unstable();
    let mut out = Vec::with_capacity(4);
    for (i, &rs) in starts.iter().enumerate() {
        if i > 0 && rs == starts[i - 1] {
            continue;
        }
        if let Some(w) = intersect_window(dil, rs, win) {
            out.push(w);
        }
    }
    out.sort_by(|a, b| (b.2 - b.1).cmp(&(a.2 - a.1)).then(a.0.cmp(&b.0)));
    out
}

/// Placement of one chart: texel offset of its bitmap corner and its rotation in quarter turns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Place {
    pub x: usize,
    pub y: usize,
    /// quarter turns (0..=3)
    pub rot: u8,
}

/// A dilated mask as a map key: its width and rows.
type MaskKey = (usize, Vec<Vec<(usize, usize)>>);

/// A placement candidate: (bottom, y, x, rot, exact mask).
type Cand = (usize, usize, usize, u8, Mask);

/// One (chart, rotation) at one scale: exact and dilated masks, the dilated mask's probe windows, the widest run of
/// every mask row and the rows in test order (widest first).
struct Prep {
    exact: Mask,
    dil: Mask,
    wins: Vec<(usize, usize, usize)>,
    need: Vec<usize>,
    r_order: Vec<usize>,
}
/// `pack_at_until` without an early stop (tests only).
#[cfg(test)]
pub(crate) fn pack_at(charts: &[PackChart], order: &[usize], s: f64, width: usize, margin: usize, rotations: u8, progress_span: Option<(usize, usize)>) -> Option<(Vec<Place>, usize)> {
    pack_at_until(charts, order, s, width, margin, rotations, progress_span, usize::MAX)
}

/// Packs at `s` texels per unit into an atlas `width` wide. Returns placements and the used height, or None when a
/// chart is wider than the atlas in every tried orientation. FYM-INT313: once the used height reaches `stop_at` the
/// try ends there and returns that height (the placements are then partial); `usize::MAX` places every chart.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_at_until(charts: &[PackChart], order: &[usize], s: f64, width: usize, margin: usize, rotations: u8, progress_span: Option<(usize, usize)>, stop_at: usize) -> Option<(Vec<Place>, usize)> {
    #[cfg(test)]
    if PACK_SERIAL.with(|c| c.get()) {
        return pack_at_serial(charts, order, s, width, margin, rotations, progress_span);
    }
    let mut atlas = Atlas::new(width, margin);
    let mut places = vec![Place { x: 0, y: 0, rot: 0 }; charts.len()];
    let mut used_h = 0usize;
    let nrot = rotations.clamp(1, 4);
    let win = atlas.win;
    // FYM-UV8b: every (chart, rotation) mask of this scale, with its probe windows and row order, is built up front
    // in parallel (pure functions of the chart, the scale and the rotation: the same bytes as built inside the serial
    // placement loop); only the placement itself stays serial
    let prep_one = |ci: usize| -> Vec<Option<Prep>> {
        (0..nrot)
            .map(|rot| {
                crate::progress::checkpoint();
                let (exact, dil) = rasterise(&charts[ci], s, margin, rot);
                if dil.w > width {
                    return None;
                }
                let wins = core_windows(&dil, win);
                // widest run per mask row: a row band whose longest free run is shorter cannot hold the chart
                let need: Vec<usize> = dil.rows.iter().map(|r| r.iter().map(|&(a, b)| b - a).max().unwrap_or(0)).collect();
                let mut r_order: Vec<usize> = (0..dil.h).collect();
                r_order.sort_by(|&a, &b| need[b].cmp(&need[a]).then(a.cmp(&b)));
                Some(Prep { exact, dil, wins, need, r_order })
            })
            .collect()
    };
    let mut preps: Vec<Vec<Option<Prep>>> =
        if rayon::current_num_threads() == 1 { order.iter().map(|&ci| prep_one(ci)).collect() } else { order.par_iter().map(|&ci| prep_one(ci)).collect() };
    // FYM-INT313: a chart too wide in every turn fails the try; known before placing, so an early stop cannot hide it
    if preps.iter().any(|p| p.iter().all(Option::is_none)) {
        return None;
    }
    // FYM-INT313: the first fit found for a dilated mask (row-major (y, x)). The atlas only gains texels, so every
    // position rejected for that mask stays rejected: the next chart with the same mask starts its search there.
    let mut hints: std::collections::BTreeMap<MaskKey, (usize, usize)> = std::collections::BTreeMap::new();
    for (step, &ci) in order.iter().enumerate() {
        if let Some((base, total)) = progress_span {
            crate::progress::tick(base + step, total);
        } else {
            crate::progress::checkpoint();
        }
        // FYM-UV8 / GLM-UV9rot: the rotations of this chart are searched against the same (read-only) atlas state, in
        // parallel on the current rayon pool, then reduced in ROTATION order with a strict `<` on (bottom, y, x): the
        // first of equal candidates wins, exactly as the serial loop did. Never reduce in completion order: a tie
        // between rotations would then pick a nondeterministic `rot`, and `rot` changes the written UVs (`turn`). A
        // rotation whose dilated chart is wider than the atlas yields None (skipped, as `continue` did). With one
        // thread the plain sequential iterator is used, so there is no rayon dispatch on the serial path and `pack_at`
        // is the t1 oracle for every other thread count.
        let atlas_r = &atlas;
        let hints_r = &hints;
        let my_preps = std::mem::take(&mut preps[step]);
        let search = |(rot, pr): (u8, Option<Prep>)| -> Option<(Cand, Mask)> {
            let atlas = atlas_r;
            crate::progress::checkpoint();
            let Prep { exact, dil, wins, need, r_order } = pr?;
            let ylimit = atlas.rows.len() + 1;
            let mut found = None;
            let key = (dil.w, dil.rows);
            let (y0, x0) = hints_r.get(&key).copied().unwrap_or((0, 0));
            let dil = Mask { w: key.0, h: dil.h, rows: key.1 };
            let mut y = y0;
            'rows: while y <= ylimit {
                let mut jumped_y = false;
                for &(rs, a_d, b_d) in &wins {
                    let ny = atlas.first_band_at_least(y + rs, b_d - a_d).saturating_sub(rs);
                    if ny > y {
                        y = ny;
                        jumped_y = true;
                        break;
                    }
                }
                if jumped_y {
                    continue;
                }
                if need.iter().enumerate().any(|(r, &n)| atlas.maxrun_at(y + r) < n) {
                    y += 1;
                    continue;
                }
                let mut x = if y == y0 { x0 } else { 0 };
                'cols: while x + dil.w <= width {
                    for &(rs, a_d, b_d) in &wins {
                        let p_max = width - dil.w + a_d;
                        let Some(p) = atlas.next_band_clear_run(y + rs, x + a_d, p_max, b_d - a_d) else {
                            break 'cols;
                        };
                        if p > x + a_d {
                            x = p - a_d;
                            continue 'cols;
                        }
                    }
                    match atlas.test(&dil, &r_order, x, y) {
                        None => {
                            found = Some((x, y));
                            break 'rows;
                        }
                        Some(nx) => x = nx.max(x + 1),
                    }
                }
                y += 1;
            }
            let (x, y) = found.expect("the empty rows below the atlas always fit");
            Some(((y + dil.h, y, x, rot, exact), dil))
        };
        let jobs: Vec<(u8, Option<Prep>)> = (0..nrot).zip(my_preps).collect();
        let cands: Vec<Option<(Cand, Mask)>> = if nrot == 1 || rayon::current_num_threads() == 1 {
            let v: Vec<Option<(Cand, Mask)>> = jobs.into_iter().map(search).collect();
            #[cfg(test)]
            ROT_TRACE.with(|t| {
                if let Some(trace) = t.borrow_mut().as_mut() {
                    trace.push((false, nrot, v.len()));
                }
            });
            v
        } else {
            let v: Vec<Option<(Cand, Mask)>> = jobs.into_par_iter().map(search).collect();
            #[cfg(test)]
            ROT_TRACE.with(|t| {
                if let Some(trace) = t.borrow_mut().as_mut() {
                    trace.push((true, nrot, v.len()));
                }
            });
            v
        };
        let mut best: Option<Cand> = None;
        for (c, dil) in cands.into_iter().flatten() {
            hints.insert((dil.w, dil.rows), (c.1, c.2));
            let better = match &best {
                None => true,
                Some((bb, by, bx, _, _)) => (c.0, c.1, c.2) < (*bb, *by, *bx),
            };
            if better {
                best = Some(c);
            }
        }
        let (bottom, y, x, rot, exact) = best?;
        atlas.place_exact(y, x, &exact);
        used_h = used_h.max(bottom);
        places[ci] = Place { x, y, rot };
        if used_h >= stop_at {
            break;
        }
    }
    Some((places, used_h))
}

/// The smallest used height above `size` from which a failed scale try of `pack` no longer depends on the height: the
/// shrink factor is at its floor, or the next scale is already at or below the best fitting one `lo`.
fn stop_height(s: f64, lo: f64, size: usize) -> usize {
    let sz = size as f64;
    let settled = |used: usize| {
        let f = (sz / used as f64).sqrt().clamp(0.7, 1.4);
        f <= 0.7 || s * f * 0.985 <= lo
    };
    let (mut a, mut b) = (size + 1, 3 * size + 3);
    while a < b {
        let m = a + (b - a) / 2;
        if settled(m) {
            b = m;
        } else {
            a = m + 1;
        }
    }
    a
}

/// Serial reference for the rotation search (tests only): the pre-GLM-UV9rot `pack_at` loop, kept verbatim. The
/// rotations are searched one after another and reduced with the same strict `<` on (bottom, y, x).
#[cfg(test)]
pub(crate) fn pack_at_serial(charts: &[PackChart], order: &[usize], s: f64, width: usize, margin: usize, rotations: u8, progress_span: Option<(usize, usize)>) -> Option<(Vec<Place>, usize)> {
    let mut atlas = Atlas::new(width, margin);
    let mut places = vec![Place { x: 0, y: 0, rot: 0 }; charts.len()];
    let mut used_h = 0usize;
    for (step, &ci) in order.iter().enumerate() {
        if let Some((base, total)) = progress_span {
            crate::progress::tick(base + step, total);
        } else {
            crate::progress::checkpoint();
        }
        let mut best: Option<Cand> = None; // (bottom, y, x, rot, exact)
        for rot in 0..rotations.clamp(1, 4) {
            crate::progress::checkpoint();
            let (exact, dil) = rasterise(&charts[ci], s, margin, rot);
            if dil.w > width {
                continue;
            }
            let wins = core_windows(&dil, atlas.win);
            // widest run per mask row: a row band whose longest free run is shorter cannot hold the chart
            let need: Vec<usize> = dil.rows.iter().map(|r| r.iter().map(|&(a, b)| b - a).max().unwrap_or(0)).collect();
            let mut r_order: Vec<usize> = (0..dil.h).collect();
            r_order.sort_by(|&a, &b| need[b].cmp(&need[a]).then(a.cmp(&b)));
            let ylimit = atlas.rows.len() + 1;
            let mut found = None;
            let mut y = 0usize;
            'rows: while y <= ylimit {
                let mut jumped_y = false;
                for &(rs, a_d, b_d) in &wins {
                    let ny = atlas.first_band_at_least(y + rs, b_d - a_d).saturating_sub(rs);
                    if ny > y {
                        y = ny;
                        jumped_y = true;
                        break;
                    }
                }
                if jumped_y {
                    continue;
                }
                if need.iter().enumerate().any(|(r, &n)| atlas.maxrun_at(y + r) < n) {
                    y += 1;
                    continue;
                }
                let mut x = 0usize;
                'cols: while x + dil.w <= width {
                    for &(rs, a_d, b_d) in &wins {
                        let p_max = width - dil.w + a_d;
                        let Some(p) = atlas.next_band_clear_run(y + rs, x + a_d, p_max, b_d - a_d) else {
                            break 'cols;
                        };
                        if p > x + a_d {
                            x = p - a_d;
                            continue 'cols;
                        }
                    }
                    match atlas.test(&dil, &r_order, x, y) {
                        None => {
                            found = Some((x, y));
                            break 'rows;
                        }
                        Some(nx) => x = nx.max(x + 1),
                    }
                }
                y += 1;
            }
            let (x, y) = found.expect("the empty rows below the atlas always fit");
            let bottom = y + dil.h;
            let better = match &best {
                None => true,
                Some((bb, by, bx, _, _)) => (bottom, y, x) < (*bb, *by, *bx),
            };
            if better {
                best = Some((bottom, y, x, rot, exact));
            }
        }
        let (bottom, y, x, rot, exact) = best?;
        atlas.place_exact(y, x, &exact);
        used_h = used_h.max(bottom);
        places[ci] = Place { x, y, rot };
    }
    Some((places, used_h))
}

/// `pack` with the serial reference `pack_at_serial` (tests only): the scale search, unchanged, over the pre-search loop.
#[cfg(test)]
pub(crate) fn pack_serial(charts: &[PackChart], size: usize, margin: usize, pp: &PackParams) -> Option<Packed> {
    PACK_SERIAL.with(|c| c.set(true));
    let r = pack(charts, size, margin, pp);
    PACK_SERIAL.with(|c| c.set(false));
    r
}

/// Result of packing: texels per unit, placements, atlas side.
pub(crate) struct Packed {
    pub scale: f64,
    pub places: Vec<Place>,
    pub tries: usize,
}

/// Heuristic, bounded search for a large texels-per-unit whose packing fits `size x size` (not proven largest).
/// Returns None when no fit is found.
pub(crate) fn pack(charts: &[PackChart], size: usize, margin: usize, pp: &PackParams) -> Option<Packed> {
    let mut order: Vec<usize> = (0..charts.len()).collect();
    order.sort_by(|&a, &b| {
        let (ea, eb) = (charts[a].ext, charts[b].ext);
        if pp.order_by_height {
            eb[1].total_cmp(&ea[1]).then((eb[0] * eb[1]).total_cmp(&(ea[0] * ea[1]))).then(a.cmp(&b))
        } else {
            (eb[0] * eb[1]).total_cmp(&(ea[0] * ea[1])).then(eb[0].total_cmp(&ea[0])).then(a.cmp(&b))
        }
    });
    let rots = pp.rotations;
    let need: f64 = charts.iter().map(|c| c.tris.iter().map(|t| 0.5 * ((t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[2][0] - t[0][0]) * (t[1][1] - t[0][1])).abs()).sum::<f64>()).sum();
    let maxext = charts.iter().map(|c| c.ext[0].max(c.ext[1])).fold(0.0f64, f64::max);
    if !(maxext > 0.0) {
        // every chart is a point: the scale moves no point, so try once at 1.0; margins can still keep the
        // charts from fitting `size x size`, then return None
        let (places, used) = pack_at_until(charts, &order, 1.0, size, margin, rots, None, size + 1)?;
        if used > size {
            return None;
        }
        return Some(Packed { scale: 1.0, places, tries: 1 });
    }
    let sz = size as f64;
    let cap = (sz - 2.0 * margin as f64 - 2.0) / maxext; // the largest chart must fit the atlas width
    if !(cap > 0.0) {
        return None;
    }
    let mut s = if need > 0.0 { (0.7 * sz * sz / need).sqrt().min(cap) } else { cap };
    let mut best: Option<(f64, Vec<Place>)> = None;
    let mut fail = f64::INFINITY;
    let mut tries = 0;
    for try_idx in 0..12 {
        tries += 1;
        let span = (!order.is_empty()).then_some((try_idx * order.len(), 12 * order.len()));
        let stop = stop_height(s, best.as_ref().map_or(0.0, |b| b.0), size);
        let Some((p, used)) = pack_at_until(charts, &order, s, size, margin, rots, span, stop) else {
            fail = fail.min(s);
            s *= 0.8;
            continue;
        };
        let fits = used <= size;
        if fits && best.as_ref().is_none_or(|b| s > b.0) {
            best = Some((s, p));
        } else if !fits {
            fail = fail.min(s);
        }
        let lo = best.as_ref().map_or(0.0, |b| b.0);
        if (fits && s >= cap) || (fail.is_finite() && fail / lo.max(1e-300) < 1.01) {
            break;
        }
        let mut next = s * (sz / used.max(1) as f64).sqrt().clamp(0.7, 1.4) * if fits { 0.995 } else { 0.985 };
        if next <= lo || next >= fail {
            next = 0.5 * (lo + fail.min(lo * 1.1 + 1e-12));
        }
        s = next.min(cap);
    }
    // no fit yet: shrink for at most 40 more tries; if none fits, return None
    if best.is_none() {
        if !order.is_empty() {
            crate::progress::tick(12 * order.len(), 12 * order.len());
        }
        let mut s2 = s;
        for _ in 0..40 {
            s2 *= 0.8;
            tries += 1;
            if let Some((p, used)) = pack_at_until(charts, &order, s2, size, margin, rots, None, size + 1) {
                if used <= size {
                    best = Some((s2, p));
                    break;
                }
            }
        }
    }
    let (scale, places) = best?;
    Some(Packed { scale, places, tries })
}

/// Chart coordinates -> atlas UV in [0, 1] (V up, origin at the bottom-left).
pub(crate) fn to_atlas(c: &PackChart, p: P2, pl: &Place, s: f64, margin: usize, size: usize) -> P2 {
    let (x, y) = turn(c, p, pl.rot);
    let m = margin as f64;
    let sz = size as f64;
    [(pl.x as f64 + x * s + m) / sz, (pl.y as f64 + y * s + m) / sz]
}
