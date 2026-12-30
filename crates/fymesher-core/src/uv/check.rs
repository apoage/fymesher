//! Stage 4: guarantees, checked on the exact output values: flipped triangles (signed area below `-eps_area`),
//! overlapping triangle pairs (interiors intersect: exact separating-axis test on the 6 edge normals, a gap or touch
//! of at most `eps` along an axis does not count; the definition of scripts/uv/uv_metrics.py `overlap_faces`), and
//! the [0, 1]^2 bound. Candidate pairs come from a uniform grid over the triangles' bounding boxes.
//! FYM-INT313: a pair that shares several cells is taken only in the cell of the low corner of its boxes'
//! intersection (the reference-point method, Dittrich and Seeger 2000, "Data redundancy and duplicate detection in
//! spatial join processing"), so no pair list is built, sorted or deduplicated.

use super::param::P2;

#[cfg(test)]
std::thread_local! {
    /// FYM-INT313: narrow-phase pair tests made by the two overlap checks on the invoking thread.
    pub(crate) static PAIR_TESTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Indices of triangles whose UV signed area is below `-eps_area`.
pub(crate) fn flipped(tris: &[[P2; 3]], eps_area: f64) -> Vec<usize> {
    tris.iter()
        .enumerate()
        .filter(|(_, t)| signed(t) < -eps_area)
        .map(|(i, _)| i)
        .collect()
}

/// FYM-F1 helper (kept for test compatibility): [`flipped`] excluding `degenerate` faces.
/// Note: the `unwrap` final guarantee check uses `flipped(tris, 0.0)` so even 3D-degenerate faces never write `< 0` UV area.
#[cfg(test)]
pub(crate) fn flipped_oriented(tris: &[[P2; 3]], eps_area: f64, degenerate: &[bool]) -> Vec<usize> {
    flipped(tris, eps_area).into_iter().filter(|&f| !degenerate[f]).collect()
}

pub(crate) fn signed(t: &[P2; 3]) -> f64 {
    0.5 * ((t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[2][0] - t[0][0]) * (t[1][1] - t[0][1]))
}

fn separated(a: &[P2; 3], b: &[P2; 3], eps: f64) -> bool {
    for tri in [a, b] {
        for k in 0..3 {
            let (p, q) = (tri[k], tri[(k + 1) % 3]);
            let n = [-(q[1] - p[1]), q[0] - p[0]];
            let l = (n[0] * n[0] + n[1] * n[1]).sqrt();
            if l <= 0.0 {
                continue;
            }
            let n = [n[0] / l, n[1] / l];
            let pr = |t: &[P2; 3]| {
                let v = t.map(|p| n[0] * p[0] + n[1] * p[1]);
                (v[0].min(v[1]).min(v[2]), v[0].max(v[1]).max(v[2]))
            };
            let ((a0, a1), (b0, b1)) = (pr(a), pr(b));
            if a1 <= b0 + eps || b1 <= a0 + eps {
                return true;
            }
        }
    }
    false
}

/// Triangles whose interior meets another triangle's interior (each listed once, ascending). Triangles with
/// |area| <= eps^2 have no interior and are skipped (as in uv_metrics.py).
pub(crate) fn overlaps(tris: &[[P2; 3]], eps: f64) -> Vec<usize> {
    let n = tris.len();
    if n < 2 {
        return Vec::new();
    }
    let bb: Vec<[f64; 4]> = tris
        .iter()
        .map(|t| {
            let xs = t.map(|p| p[0]);
            let ys = t.map(|p| p[1]);
            [xs[0].min(xs[1]).min(xs[2]), ys[0].min(ys[1]).min(ys[2]), xs[0].max(xs[1]).max(xs[2]), ys[0].max(ys[1]).max(ys[2])]
        })
        .collect();
    let live: Vec<usize> = (0..n).filter(|&i| signed(&tris[i]).abs() > eps * eps).collect();
    if live.len() < 2 {
        return Vec::new();
    }
    let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &i in &live {
        x0 = x0.min(bb[i][0]);
        y0 = y0.min(bb[i][1]);
        x1 = x1.max(bb[i][2]);
        y1 = y1.max(bb[i][3]);
    }
    let g = ((live.len() as f64).sqrt().ceil() as usize).clamp(1, 1024);
    let (cw, ch) = (((x1 - x0) / g as f64).max(1e-300), ((y1 - y0) / g as f64).max(1e-300));
    let cell = |x: f64, w: f64, o: f64| (((x - o) / w).floor().max(0.0) as usize).min(g - 1);
    let mut grid: Vec<Vec<u32>> = vec![Vec::new(); g * g];
    for &i in &live {
        for cy in cell(bb[i][1], ch, y0)..=cell(bb[i][3], ch, y0) {
            for cx in cell(bb[i][0], cw, x0)..=cell(bb[i][2], cw, x0) {
                grid[cy * g + cx].push(i as u32);
            }
        }
    }
    let mut hit = vec![false; n];
    for (ci, c) in grid.iter().enumerate() {
        for (k, &i) in c.iter().enumerate() {
            for &j in &c[k + 1..] {
                let (i, j) = (i.min(j) as usize, i.max(j) as usize);
                let (a, b) = (&bb[i], &bb[j]);
                if a[0] < b[2] - eps && b[0] < a[2] - eps && a[1] < b[3] - eps && b[1] < a[3] - eps {
                    // this cell owns the pair; a pair of two already listed triangles changes nothing
                    if ci != cell(a[1].max(b[1]), ch, y0) * g + cell(a[0].max(b[0]), cw, x0) || (hit[i] && hit[j]) {
                        continue;
                    }
                    #[cfg(test)]
                    PAIR_TESTS.with(|c| c.set(c.get() + 1));
                    if !separated(&tris[i], &tris[j], eps) {
                        hit[i] = true;
                        hit[j] = true;
                    }
                }
            }
        }
    }
    (0..n).filter(|&i| hit[i]).collect()
}

/// FYM-UV5 / FYM-UV5v: [`overlaps`] for written UVs on the 2^-24 grid in [0, 1], exactly: the values become integers
/// (x * 2^24) and two triangles of non-zero UV area (positive or flipped, normalised to CCW) overlap if and only if
/// their open interiors meet: tested by the exact `i128` 6-edge Separating Axis Theorem (`int(A) cap int(B) == empty`
/// iff an oriented CCW edge of `A` or of `B` weakly separates the other triangle's three vertices). Unlike [`overlaps`]'
/// `eps` (which lets a sub-grid penetration up to 1e-9 pass) and UV4's edge-crossing + corner + centroid heuristic
/// (which misses vertex-on-edge penetrations whose centroids stay outside), 6-edge SAT is necessary and sufficient.
pub(crate) fn overlaps_exact_grid(tris: &[[P2; 3]]) -> Vec<usize> {
    const G: f64 = (1u64 << 24) as f64;
    let n = tris.len();
    let mut it: Vec<[[i64; 2]; 3]> = tris.iter().map(|t| t.map(|p| [(p[0] * G) as i64, (p[1] * G) as i64])).collect();
    debug_assert!(tris.iter().zip(&it).all(|(t, q)| (0..3).all(|c| q[c][0] as f64 == t[c][0] * G && q[c][1] as f64 == t[c][1] * G)), "off the 2^-24 grid");
    let orient = |a: [i64; 2], b: [i64; 2], c: [i64; 2]| -> i128 { (b[0] - a[0]) as i128 * (c[1] - a[1]) as i128 - (b[1] - a[1]) as i128 * (c[0] - a[0]) as i128 };
    let mut live: Vec<usize> = Vec::with_capacity(n);
    for (i, t) in it.iter_mut().enumerate() {
        let o = orient(t[0], t[1], t[2]);
        if o < 0 {
            t.swap(1, 2);
        }
        if o != 0 {
            live.push(i);
        }
    }
    if live.len() < 2 {
        return Vec::new();
    }
    let bb: Vec<[i64; 4]> = it
        .iter()
        .map(|t| [t[0][0].min(t[1][0]).min(t[2][0]), t[0][1].min(t[1][1]).min(t[2][1]), t[0][0].max(t[1][0]).max(t[2][0]), t[0][1].max(t[1][1]).max(t[2][1])])
        .collect();
    let separated_exact = |s: &[[i64; 2]; 3], t: &[[i64; 2]; 3]| -> bool {
        (0..3).any(|i| t.iter().all(|&p| orient(s[i], s[(i + 1) % 3], p) <= 0))
            || (0..3).any(|j| s.iter().all(|&p| orient(t[j], t[(j + 1) % 3], p) <= 0))
    };
    let meet = |s: &[[i64; 2]; 3], t: &[[i64; 2]; 3]| !separated_exact(s, t);
    // broad phase: uniform grid over the live boxes (as in `overlaps`)
    let (mut x0, mut y0, mut x1, mut y1) = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
    for &i in &live {
        x0 = x0.min(bb[i][0]);
        y0 = y0.min(bb[i][1]);
        x1 = x1.max(bb[i][2]);
        y1 = y1.max(bb[i][3]);
    }
    let g = ((live.len() as f64).sqrt().ceil() as i64).clamp(1, 1024);
    let (cw, ch) = (((x1 - x0) / g + 1).max(1), ((y1 - y0) / g + 1).max(1));
    let cell = |v: i64, w: i64, o: i64| ((v - o) / w).clamp(0, g - 1) as usize;
    let gu = g as usize;
    let mut grid: Vec<Vec<u32>> = vec![Vec::new(); gu * gu];
    for &i in &live {
        for cy in cell(bb[i][1], ch, y0)..=cell(bb[i][3], ch, y0) {
            for cx in cell(bb[i][0], cw, x0)..=cell(bb[i][2], cw, x0) {
                grid[cy * gu + cx].push(i as u32);
            }
        }
    }
    let mut hit = vec![false; n];
    for (ci, c) in grid.iter().enumerate() {
        for (k, &i) in c.iter().enumerate() {
            for &j in &c[k + 1..] {
                let (i, j) = (i.min(j) as usize, i.max(j) as usize);
                let (a, b) = (&bb[i], &bb[j]);
                // open boxes must overlap for open interiors to meet
                if a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3] {
                    // this cell owns the pair; a pair of two already listed triangles changes nothing
                    if ci != cell(a[1].max(b[1]), ch, y0) * gu + cell(a[0].max(b[0]), cw, x0) || (hit[i] && hit[j]) {
                        continue;
                    }
                    #[cfg(test)]
                    PAIR_TESTS.with(|c| c.set(c.get() + 1));
                    if meet(&it[i], &it[j]) {
                        hit[i] = true;
                        hit[j] = true;
                    }
                }
            }
        }
    }
    (0..n).filter(|&i| hit[i]).collect()
}
