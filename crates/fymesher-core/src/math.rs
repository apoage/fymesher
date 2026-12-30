//! Minimal f64 3-vector helpers (no external linear-algebra dependency in M0).

pub type V3 = [f64; 3];

#[inline]
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
pub fn neg(a: V3) -> V3 {
    [-a[0], -a[1], -a[2]]
}
#[inline]
pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
pub fn norm2(a: V3) -> f64 {
    dot(a, a)
}
#[inline]
pub fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}
#[inline]
pub fn dist(a: V3, b: V3) -> f64 {
    norm(sub(a, b))
}
#[inline]
pub fn dist2(a: V3, b: V3) -> f64 {
    norm2(sub(a, b))
}
#[inline]
pub fn normalize(a: V3) -> V3 {
    let n = norm(a);
    if n > 0.0 {
        scale(a, 1.0 / n)
    } else {
        [0.0, 0.0, 0.0]
    }
}
#[inline]
pub fn lerp(a: V3, b: V3, t: f64) -> V3 {
    add(a, scale(sub(b, a), t))
}
#[inline]
pub fn mid(a: V3, b: V3) -> V3 {
    scale(add(a, b), 0.5)
}
/// Unnormalised triangle normal (length = 2 * area).
#[inline]
pub fn tri_normal_raw(a: V3, b: V3, c: V3) -> V3 {
    cross(sub(b, a), sub(c, a))
}

/// Closest point on segment [a,b] to p.
pub fn closest_on_segment(p: V3, a: V3, b: V3) -> V3 {
    let ab = sub(b, a);
    let l2 = norm2(ab);
    if l2 == 0.0 {
        return a;
    }
    let t = (dot(sub(p, a), ab) / l2).clamp(0.0, 1.0);
    add(a, scale(ab, t))
}

/// Closest point on triangle (a,b,c) to p (Ericson, Real-Time Collision Detection, 5.1.5).
pub fn closest_on_triangle(p: V3, a: V3, b: V3, c: V3) -> V3 {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 && d1 - d3 > 0.0 {
        let v = d1 / (d1 - d3);
        return add(a, scale(ab, v));
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 && d2 - d6 > 0.0 {
        let w = d2 / (d2 - d6);
        return add(a, scale(ac, w));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return add(b, scale(sub(c, b), w));
    }
    // Collinear corners (sin of the angle at `a` <= 1e-12): va, vb, vc are rounding noise; the triangle is its edges.
    if norm2(cross(ab, ac)) <= 1e-24 * norm2(ab) * norm2(ac) {
        let (mut q, r, s) = (closest_on_segment(p, a, b), closest_on_segment(p, b, c), closest_on_segment(p, c, a));
        for x in [r, s] {
            if norm2(sub(p, x)) < norm2(sub(p, q)) {
                q = x;
            }
        }
        return q;
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    add(a, add(scale(ab, v), scale(ac, w)))
}

/// FYM-FIX332: whether a face of corners `p` has no area worth a direction: `norm` (the length of its raw normal) at
/// or under `rel` x the square of its longest side from the first corner. A ratio, so the same at every scale.
#[inline]
pub fn degenerate_area(norm: f64, p: &[V3], rel: f64) -> bool {
    let side2 = p.iter().skip(1).map(|&q| norm2(sub(q, p[0]))).fold(0.0, f64::max);
    norm <= rel * side2
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn closest_point_triangle_coincident_vertices_stay_finite() {
        // a == b, c distinct: p projects onto the a-c side; must not be NaN (0/0 in the AB edge branch).
        let (a, c) = ([0.0, 0.0, 0.0], [0.0, 2.0, 0.0]);
        let q = closest_on_triangle([1.0, 1.0, 0.0], a, a, c);
        assert!(q.iter().all(|x| x.is_finite()), "{q:?}");
        assert!(dist(q, [0.0, 1.0, 0.0]) < 1e-12, "{q:?}");
        // a == c, b distinct.
        let b = [2.0, 0.0, 0.0];
        let q = closest_on_triangle([1.0, 1.0, 0.0], a, b, a);
        assert!(dist(q, [1.0, 0.0, 0.0]) < 1e-12, "{q:?}");
    }
    #[test]
    fn closest_point_triangle_collinear_distinct_vertices() {
        let nearest_edge = |p: V3, a: V3, b: V3, c: V3| {
            [(a, b), (b, c), (c, a)].iter().map(|&(u, v)| dist(p, closest_on_segment(p, u, v))).fold(f64::MAX, f64::min)
        };
        // the reviewer's face (FYM-ADV201): three distinct corners on one line, up to rounding
        let a = [0.4915752617286737, 0.19099460717774752, -0.35429949586048326];
        let b = [-0.9233978084037635, 0.23049220890954247, 0.09693772895680919];
        let c = [1.931924244003514, 0.15078866145514586, -0.8136291405365322];
        let p = [-0.8356046492454655, 1.437559446075954, -0.24780545502921236];
        let d = dist(p, closest_on_triangle(p, a, b, c));
        assert!((d - nearest_edge(p, a, b, c)).abs() < 1e-9, "{d} vs {}", nearest_edge(p, a, b, c));
        // fuzz: c on the line a-b, at several scales
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut unit = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        };
        for scl in [1.0, 1e-30, 1e-10, 1e10, 1e30] {
            let mut wrong = 0;
            for _ in 0..40000 {
                let a = [unit(), unit(), unit()];
                let b = [unit(), unit(), unit()];
                let t = 2.0 * unit();
                let c = add(a, scale(sub(b, a), t));
                let p = scale([unit(), unit(), unit()], 1.5 * scl);
                let (a, b, c) = (scale(a, scl), scale(b, scl), scale(c, scl));
                let d = dist(p, closest_on_triangle(p, a, b, c));
                let err = (d - nearest_edge(p, a, b, c)).abs();
                if err.is_nan() || err > 1e-6 * scl {
                    wrong += 1;
                }
            }
            assert_eq!(wrong, 0, "scale {scl:e}");
        }
    }
    #[test]
    fn closest_point_triangle_regions() {
        let (a, b, c) = ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        assert!(dist(closest_on_triangle([0.2, 0.2, 1.0], a, b, c), [0.2, 0.2, 0.0]) < 1e-12);
        assert_eq!(closest_on_triangle([-1.0, -1.0, 0.0], a, b, c), a);
        assert_eq!(closest_on_triangle([2.0, -0.1, 0.0], a, b, c), b);
        let q = closest_on_triangle([1.0, 1.0, 0.0], a, b, c);
        assert!((q[0] - 0.5).abs() < 1e-12 && (q[1] - 0.5).abs() < 1e-12);
    }
}
