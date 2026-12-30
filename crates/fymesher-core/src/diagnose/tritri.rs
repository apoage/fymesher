//! Triangle-triangle intersection test of Moller 1997 ("A Fast Triangle-Triangle Intersection Test", Journal of
//! Graphics Tools 2(2)): plane rejection, interval overlap on the line of the two planes, and the coplanar case by
//! 2D edge-edge / point-in-triangle tests. f64; a signed distance within a relative tolerance counts as 0, so faces
//! that only touch count as intersecting (as in the paper).

use crate::math::*;

#[inline]
fn plane_dists(n: V3, p0: V3, q: [V3; 3], tol: f64) -> [f64; 3] {
    let d = -dot(n, p0);
    q.map(|x| {
        let s = dot(n, x) + d;
        if s.abs() <= tol {
            0.0
        } else {
            s
        }
    })
}

/// Interval of a triangle on the intersection line: projections `p` of its vertices, signed plane distances `d` of
/// the vertices to the other triangle's plane. None when all three distances are 0 (coplanar).
fn interval(p: [f64; 3], d: [f64; 3]) -> Option<(f64, f64)> {
    // the vertex alone on its side is `k`; the other two are `i`, `j`
    let k = if d[0] * d[1] > 0.0 {
        2
    } else if d[0] * d[2] > 0.0 {
        1
    } else if d[1] * d[2] > 0.0 || d[0] != 0.0 {
        0
    } else if d[1] != 0.0 {
        1
    } else if d[2] != 0.0 {
        2
    } else {
        return None;
    };
    let (i, j) = ((k + 1) % 3, (k + 2) % 3);
    let cut = |a: usize| -> f64 {
        let den = d[k] - d[a];
        if den == 0.0 {
            p[a]
        } else {
            p[k] + (p[a] - p[k]) * d[k] / den
        }
    };
    let (a, b) = (cut(i), cut(j));
    Some(if a <= b { (a, b) } else { (b, a) })
}

fn seg_seg_2d(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    let orient = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
    let on = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| {
        r[0] >= p[0].min(q[0]) && r[0] <= p[0].max(q[0]) && r[1] >= p[1].min(q[1]) && r[1] <= p[1].max(q[1])
    };
    let (o1, o2, o3, o4) = (orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b));
    if ((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0)) && ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0)) {
        return true;
    }
    (o1 == 0.0 && on(a, b, c)) || (o2 == 0.0 && on(a, b, d)) || (o3 == 0.0 && on(c, d, a)) || (o4 == 0.0 && on(c, d, b))
}

fn point_in_tri_2d(p: [f64; 2], t: [[f64; 2]; 3]) -> bool {
    let s = |a: [f64; 2], b: [f64; 2]| (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    let (d0, d1, d2) = (s(t[0], t[1]), s(t[1], t[2]), s(t[2], t[0]));
    (d0 >= 0.0 && d1 >= 0.0 && d2 >= 0.0) || (d0 <= 0.0 && d1 <= 0.0 && d2 <= 0.0)
}

/// Coplanar triangles (normal `n`): project onto the axis plane where `n` is largest, then any edge pair crossing or
/// one triangle's vertex inside the other.
fn coplanar(n: V3, v: [V3; 3], u: [V3; 3]) -> bool {
    let a = n.map(f64::abs);
    let (i0, i1) = if a[0] > a[1] {
        if a[0] > a[2] {
            (1, 2)
        } else {
            (0, 1)
        }
    } else if a[2] > a[1] {
        (0, 1)
    } else {
        (0, 2)
    };
    let p = |x: V3| [x[i0], x[i1]];
    let (v2, u2) = (v.map(p), u.map(p));
    for i in 0..3 {
        for j in 0..3 {
            if seg_seg_2d(v2[i], v2[(i + 1) % 3], u2[j], u2[(j + 1) % 3]) {
                return true;
            }
        }
    }
    point_in_tri_2d(v2[0], u2) || point_in_tri_2d(u2[0], v2)
}

/// Do triangles `v` and `u` intersect (touching counts)? Degenerate (zero-area) triangles never intersect.
pub fn tri_tri(v: [V3; 3], u: [V3; 3]) -> bool {
    let n1 = cross(sub(v[1], v[0]), sub(v[2], v[0]));
    let n2 = cross(sub(u[1], u[0]), sub(u[2], u[0]));
    let (l1, l2) = (norm(n1), norm(n2));
    if l1 == 0.0 || l2 == 0.0 {
        return false;
    }
    let ext = v.iter().chain(u.iter()).flat_map(|p| p.iter()).fold(0.0f64, |m, x| m.max(x.abs())).max(1e-300);
    // distances are |n| x length: tolerance 1e-12 x the coordinate scale
    let du = plane_dists(n1, v[0], u, 1e-12 * l1 * ext);
    if du[0] * du[1] > 0.0 && du[0] * du[2] > 0.0 {
        return false;
    }
    let dv = plane_dists(n2, u[0], v, 1e-12 * l2 * ext);
    if dv[0] * dv[1] > 0.0 && dv[0] * dv[2] > 0.0 {
        return false;
    }
    let dd = cross(n1, n2);
    let a = dd.map(f64::abs);
    let ax = if a[0] >= a[1] && a[0] >= a[2] {
        0
    } else if a[1] >= a[2] {
        1
    } else {
        2
    };
    let (iv, iu) = match (interval(v.map(|p| p[ax]), dv), interval(u.map(|p| p[ax]), du)) {
        (Some(x), Some(y)) => (x, y),
        _ => return coplanar(n1, v, u),
    };
    if du == [0.0; 3] || dv == [0.0; 3] {
        return coplanar(n1, v, u);
    }
    !(iv.1 < iu.0 || iu.1 < iv.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crossing_and_separate() {
        let a = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]];
        // pierces a through its interior
        let b = [[0.5, 0.5, -1.0], [0.5, 0.5, 1.0], [1.0, 0.2, 0.0]];
        assert!(tri_tri(a, b));
        // same, lifted above
        let c = b.map(|p| [p[0], p[1], p[2] + 5.0]);
        assert!(!tri_tri(a, c));
        // plane crosses but intervals do not overlap
        let d = [[5.0, 5.0, -1.0], [5.0, 5.0, 1.0], [6.0, 5.0, 0.0]];
        assert!(!tri_tri(a, d));
    }

    #[test]
    fn coplanar_cases() {
        let a = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]];
        let inside = [[0.2, 0.2, 0.0], [0.5, 0.2, 0.0], [0.2, 0.5, 0.0]];
        assert!(tri_tri(a, inside));
        let apart = [[3.0, 3.0, 0.0], [4.0, 3.0, 0.0], [3.0, 4.0, 0.0]];
        assert!(!tri_tri(a, apart));
    }
}
