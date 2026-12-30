//! Small procedural meshes for tests and examples.

use crate::math::*;
use crate::mesh::TriMesh;
use std::collections::HashMap;

/// Axis-aligned unit cube centred at the origin, 12 outward-facing triangles.
pub fn cube() -> TriMesh {
    let p = vec![
        [-0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5],
    ];
    let t = vec![
        [0, 2, 1], [0, 3, 2], // -z
        [4, 5, 6], [4, 6, 7], // +z
        [0, 1, 5], [0, 5, 4], // -y
        [3, 7, 6], [3, 6, 2], // +y
        [0, 4, 7], [0, 7, 3], // -x
        [1, 2, 6], [1, 6, 5], // +x
    ];
    TriMesh::new(p, t)
}

/// Icosphere of radius `r` with `subdiv` midpoint subdivisions (20 * 4^subdiv triangles).
pub fn icosphere(r: f64, subdiv: u32) -> TriMesh {
    let g = (1.0 + 5f64.sqrt()) / 2.0;
    let mut p: Vec<V3> = vec![
        [-1.0, g, 0.0], [1.0, g, 0.0], [-1.0, -g, 0.0], [1.0, -g, 0.0],
        [0.0, -1.0, g], [0.0, 1.0, g], [0.0, -1.0, -g], [0.0, 1.0, -g],
        [g, 0.0, -1.0], [g, 0.0, 1.0], [-g, 0.0, -1.0], [-g, 0.0, 1.0],
    ];
    let mut t: Vec<[u32; 3]> = vec![
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];
    for v in p.iter_mut() {
        *v = scale(normalize(*v), r);
    }
    for _ in 0..subdiv {
        let mut cache: HashMap<(u32, u32), u32> = HashMap::new();
        let mut nt = Vec::with_capacity(t.len() * 4);
        let mut midv = |a: u32, b: u32, p: &mut Vec<V3>| -> u32 {
            let k = if a < b { (a, b) } else { (b, a) };
            *cache.entry(k).or_insert_with(|| {
                p.push(scale(normalize(mid(p[a as usize], p[b as usize])), r));
                (p.len() - 1) as u32
            })
        };
        for &[a, b, c] in &t {
            let ab = midv(a, b, &mut p);
            let bc = midv(b, c, &mut p);
            let ca = midv(c, a, &mut p);
            nt.extend_from_slice(&[[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        t = nt;
    }
    TriMesh::new(p, t)
}

/// Flat n x n quad grid on [0,1]^2 (z = 0), split into triangles; an open mesh with a boundary.
pub fn grid(n: u32) -> TriMesh {
    let mut p = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            p.push([i as f64 / n as f64, j as f64 / n as f64, 0.0]);
        }
    }
    let id = |i: u32, j: u32| j * (n + 1) + i;
    let mut t = Vec::new();
    for j in 0..n {
        for i in 0..n {
            t.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            t.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    TriMesh::new(p, t)
}

// Pure regression coverage of documented fixture contracts (not a bug fix).
#[cfg(test)]
mod fixture_contract_tests {
    use super::*;

    /// Every directed edge occurs once; closed oriented manifold iff each reverse also occurs once.
    fn directed_edges(m: &TriMesh) -> HashMap<(u32, u32), u32> {
        let mut e = HashMap::new();
        for &[a, b, c] in &m.triangles {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                *e.entry((u, v)).or_insert(0) += 1;
            }
        }
        e
    }

    fn signed_volume(m: &TriMesh) -> f64 {
        m.triangles
            .iter()
            .map(|&[a, b, c]| {
                dot(m.positions[a as usize], cross(m.positions[b as usize], m.positions[c as usize])) / 6.0
            })
            .sum()
    }

    #[test]
    fn cube_is_closed_outward_unit_cube() {
        let m = cube();
        assert_eq!(m.positions.len(), 8);
        assert_eq!(m.triangles.len(), 12);
        let e = directed_edges(&m);
        assert_eq!(e.len(), 36);
        for (&(u, v), &n) in &e {
            assert_eq!(n, 1);
            assert_eq!(e.get(&(v, u)), Some(&1));
        }
        assert!((signed_volume(&m) - 1.0).abs() < 1e-12);
        for &[a, b, c] in &m.triangles {
            let (pa, pb, pc) = (m.positions[a as usize], m.positions[b as usize], m.positions[c as usize]);
            let n = cross(sub(pb, pa), sub(pc, pa));
            let centroid = scale(add(add(pa, pb), pc), 1.0 / 3.0);
            assert!(dot(n, centroid) > 0.0, "triangle {a},{b},{c} faces inward");
        }
    }

    #[test]
    fn icosphere_counts_radius_and_orientation() {
        for (r, s) in [(1.0, 0u32), (2.5, 1), (0.5, 2)] {
            let m = icosphere(r, s);
            let f = 4usize.pow(s);
            assert_eq!(m.triangles.len(), 20 * f);
            assert_eq!(m.positions.len(), 10 * f + 2);
            for p in &m.positions {
                assert!((norm(*p) - r).abs() < 1e-12);
            }
            let e = directed_edges(&m);
            for (&(u, v), &n) in &e {
                assert_eq!(n, 1);
                assert_eq!(e.get(&(v, u)), Some(&1));
            }
            assert!(signed_volume(&m) > 0.0);
            assert!(m.triangles.iter().all(|t| t.iter().all(|&i| (i as usize) < m.positions.len())));
        }
    }

    #[test]
    fn icosphere_is_deterministic() {
        let (a, b) = (icosphere(1.0, 2), icosphere(1.0, 2));
        assert_eq!(a.triangles, b.triangles);
        assert_eq!(a.positions, b.positions);
    }

    #[test]
    fn grid_counts_orientation_and_boundary() {
        let n = 3u32;
        let m = grid(n);
        assert_eq!(m.positions.len(), 16);
        assert_eq!(m.triangles.len(), 18);
        for &[a, b, c] in &m.triangles {
            let (pa, pb, pc) = (m.positions[a as usize], m.positions[b as usize], m.positions[c as usize]);
            assert!(cross(sub(pb, pa), sub(pc, pa))[2] > 0.0);
        }
        let e = directed_edges(&m);
        let boundary = e.keys().filter(|&&(u, v)| !e.contains_key(&(v, u))).count();
        assert_eq!(boundary, 4 * n as usize);
    }
}
