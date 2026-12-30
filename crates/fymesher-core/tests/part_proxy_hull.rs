//! FYM-RT4v: 200 seeded random point-cloud property tests for `fymesher_core::part_proxy::convex_hull`
//! against the pre-RT4 `convex_hull_reference` oracle (volume within 1e-9 relative, convexity within eps,
//! closed genus-0 2-manifold with single-fan vertex links).

use fymesher_core::halfedge::{topology_report, HalfEdgeMesh, INVALID};
use fymesher_core::math::{cross, dot, norm, sub, V3};
use fymesher_core::mesh::TriMesh;
use fymesher_core::part_proxy::convex_hull;

/// Pre-RT4 O(n * F^2) incremental hull kept verbatim as the reference oracle.
fn convex_hull_reference(pts: &[V3]) -> Option<TriMesh> {
    if pts.len() < 4 || pts.iter().any(|p| p.iter().any(|c| !c.is_finite())) {
        return None;
    }
    let mut lo = pts[0];
    let mut hi = pts[0];
    for p in pts {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let diag = norm(sub(hi, lo));
    if diag <= 0.0 {
        return None;
    }
    let eps = 1e-9 * diag;
    let axis = (0..3).max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b])).then(b.cmp(&a)))?;
    let i0 = (0..pts.len()).min_by(|&a, &b| pts[a][axis].total_cmp(&pts[b][axis]).then(a.cmp(&b)))?;
    let i1 = (0..pts.len()).max_by(|&a, &b| pts[a][axis].total_cmp(&pts[b][axis]).then(b.cmp(&a)))?;
    let d01 = sub(pts[i1], pts[i0]);
    let i2 = (0..pts.len()).max_by(|&a, &b| {
        norm(cross(d01, sub(pts[a], pts[i0]))).total_cmp(&norm(cross(d01, sub(pts[b], pts[i0])))).then(b.cmp(&a))
    })?;
    let n012 = cross(d01, sub(pts[i2], pts[i0]));
    if norm(n012) <= eps * diag {
        return None;
    }
    let i3 = (0..pts.len()).max_by(|&a, &b| {
        dot(n012, sub(pts[a], pts[i0])).abs().total_cmp(&dot(n012, sub(pts[b], pts[i0])).abs()).then(b.cmp(&a))
    })?;
    let h = dot(n012, sub(pts[i3], pts[i0])) / norm(n012);
    if h.abs() <= eps {
        return None;
    }
    let mut faces: Vec<[usize; 3]> = if h > 0.0 {
        vec![[i0, i2, i1], [i0, i1, i3], [i1, i2, i3], [i2, i0, i3]]
    } else {
        vec![[i0, i1, i2], [i0, i3, i1], [i1, i3, i2], [i2, i3, i0]]
    };
    let signed = |f: &[usize; 3], p: V3| -> f64 {
        let n = cross(sub(pts[f[1]], pts[f[0]]), sub(pts[f[2]], pts[f[0]]));
        dot(n, sub(p, pts[f[0]])) / norm(n).max(f64::MIN_POSITIVE)
    };
    for (pi, &p) in pts.iter().enumerate() {
        if [i0, i1, i2, i3].contains(&pi) {
            continue;
        }
        let vis: Vec<bool> = faces.iter().map(|f| signed(f, p) > eps).collect();
        if !vis.iter().any(|&v| v) {
            continue;
        }
        let mut horizon: Vec<(usize, usize)> = Vec::new();
        for (fi, f) in faces.iter().enumerate() {
            if !vis[fi] {
                continue;
            }
            for k in 0..3 {
                let (a, b) = (f[k], f[(k + 1) % 3]);
                let twin_stays = faces.iter().enumerate().any(|(gi, g)| {
                    !vis[gi] && (0..3).any(|j| g[j] == b && g[(j + 1) % 3] == a)
                });
                if twin_stays {
                    horizon.push((a, b));
                }
            }
        }
        let mut next: Vec<[usize; 3]> = faces.iter().enumerate().filter(|(i, _)| !vis[*i]).map(|(_, f)| *f).collect();
        for (a, b) in horizon {
            next.push([a, b, pi]);
        }
        faces = next;
    }
    let mut used: Vec<usize> = faces.iter().flatten().copied().collect();
    used.sort_unstable();
    used.dedup();
    let positions: Vec<V3> = used.iter().map(|&i| pts[i]).collect();
    let tris: Vec<[u32; 3]> = faces
        .iter()
        .map(|f| {
            let m = |i: usize| used.binary_search(&i).expect("hull vertex") as u32;
            [m(f[0]), m(f[1]), m(f[2])]
        })
        .collect();
    Some(TriMesh::new(positions, tris))
}

fn lcg(state: &mut u64) -> f64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

fn lcg_usize(state: &mut u64, lo: usize, hi: usize) -> usize {
    lo + ((lcg(state) * ((hi - lo + 1) as f64)) as usize).min(hi - lo)
}

fn signed_volume(m: &TriMesh) -> f64 {
    m.triangles
        .iter()
        .map(|t| dot(m.positions[t[0] as usize], cross(m.positions[t[1] as usize], m.positions[t[2] as usize])) / 6.0)
        .sum()
}

fn cloud_diag(pts: &[V3]) -> f64 {
    let mut lo = pts[0];
    let mut hi = pts[0];
    for p in pts {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    norm(sub(hi, lo))
}

fn build_seeded_cloud(idx: usize) -> (&'static str, Vec<V3>) {
    let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ ((idx as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    // Warm up LCG
    for _ in 0..4 {
        let _ = lcg(&mut s);
    }
    match idx {
        // 0..15: collinear clouds (10..300 points, with duplicates) -> None
        0..=14 => {
            let n = lcg_usize(&mut s, 10, 300);
            let origin = [lcg(&mut s) * 4.0 - 2.0, lcg(&mut s) * 4.0 - 2.0, lcg(&mut s) * 4.0 - 2.0];
            let dir = [lcg(&mut s) - 0.5 + 0.1, lcg(&mut s) - 0.5, lcg(&mut s) - 0.5];
            let mut pts = Vec::with_capacity(n);
            for i in 0..n {
                if i > 0 && i % 5 == 0 {
                    pts.push(pts[i / 2]);
                } else {
                    let t = lcg(&mut s) * 10.0 - 5.0;
                    pts.push([origin[0] + t * dir[0], origin[1] + t * dir[1], origin[2] + t * dir[2]]);
                }
            }
            ("collinear", pts)
        }
        // 15..30: coplanar clouds (10..400 points in tilted plane, with duplicates) -> None
        15..=29 => {
            let n = lcg_usize(&mut s, 10, 400);
            let o = [lcg(&mut s) - 0.5, lcg(&mut s) - 0.5, lcg(&mut s) - 0.5];
            let u = [1.0, 0.3 * (lcg(&mut s) - 0.5), -0.7 * (lcg(&mut s) - 0.5)];
            let v = [-0.2 * (lcg(&mut s) - 0.5), 1.0, 0.5 * (lcg(&mut s) - 0.5)];
            let mut pts = Vec::with_capacity(n);
            for i in 0..n {
                if i > 0 && i % 7 == 0 {
                    pts.push(pts[i - 1]);
                } else {
                    let (a, b) = (lcg(&mut s) * 6.0 - 3.0, lcg(&mut s) * 6.0 - 3.0);
                    pts.push([o[0] + a * u[0] + b * v[0], o[1] + a * u[1] + b * v[1], o[2] + a * u[2] + b * v[2]]);
                }
            }
            ("coplanar", pts)
        }
        // 30..35: all-duplicate single-point clouds (10..100 points) -> None
        30..=34 => {
            let n = lcg_usize(&mut s, 10, 100);
            let p = [lcg(&mut s) * 10.0 - 5.0, lcg(&mut s) * 10.0 - 5.0, lcg(&mut s) * 10.0 - 5.0];
            ("all_duplicate", vec![p; n])
        }
        // 35..60: cube's 8 corners + duplicates, coplanar face points, collinear edge points, interior points (10..1000)
        35..=59 => {
            let n = if idx == 35 { 10 } else { lcg_usize(&mut s, 10, 1000) };
            let scale = 0.5 + 5.0 * lcg(&mut s);
            let shift = [lcg(&mut s) - 0.5, lcg(&mut s) - 0.5, lcg(&mut s) - 0.5];
            let mut pts: Vec<V3> = (0..8)
                .map(|i| {
                    [
                        shift[0] + scale * (i & 1) as f64,
                        shift[1] + scale * ((i >> 1) & 1) as f64,
                        shift[2] + scale * ((i >> 2) & 1) as f64,
                    ]
                })
                .collect();
            while pts.len() < n {
                match pts.len() % 4 {
                    0 => {
                        // Exact duplicate of one of the 8 corners
                        let k = lcg_usize(&mut s, 0, 7);
                        pts.push(pts[k]);
                    }
                    1 => {
                        // Coplanar point on one of the 6 cube faces
                        let face_axis = lcg_usize(&mut s, 0, 2);
                        let side = (lcg_usize(&mut s, 0, 1)) as f64;
                        let mut p = [lcg(&mut s), lcg(&mut s), lcg(&mut s)];
                        p[face_axis] = side;
                        pts.push([shift[0] + scale * p[0], shift[1] + scale * p[1], shift[2] + scale * p[2]]);
                    }
                    2 => {
                        // Collinear point on one of the 12 cube edges
                        let edge_axis = lcg_usize(&mut s, 0, 2);
                        let mut p = [
                            (lcg_usize(&mut s, 0, 1)) as f64,
                            (lcg_usize(&mut s, 0, 1)) as f64,
                            (lcg_usize(&mut s, 0, 1)) as f64,
                        ];
                        p[edge_axis] = lcg(&mut s);
                        pts.push([shift[0] + scale * p[0], shift[1] + scale * p[1], shift[2] + scale * p[2]]);
                    }
                    _ => {
                        // Strictly interior point
                        let p = [0.05 + 0.9 * lcg(&mut s), 0.05 + 0.9 * lcg(&mut s), 0.05 + 0.9 * lcg(&mut s)];
                        pts.push([shift[0] + scale * p[0], shift[1] + scale * p[1], shift[2] + scale * p[2]]);
                    }
                }
            }
            ("cube_corners_coplanar_collinear_dup", pts)
        }
        // 60..105: points on a sphere / ellipsoid (10..5000 points, including exact 5000)
        60..=104 => {
            let n = match idx {
                60 => 10,
                61 => 5000,
                62 => 3500,
                63 => 2500,
                _ => lcg_usize(&mut s, 12, 1500),
            };
            let radii = [0.5 + 2.0 * lcg(&mut s), 0.5 + 2.0 * lcg(&mut s), 0.5 + 2.0 * lcg(&mut s)];
            let mut pts = Vec::with_capacity(n);
            for i in 0..n {
                if i > 0 && i % 31 == 0 {
                    pts.push(pts[i / 3]); // occasional duplicate on sphere
                } else {
                    // Box-Muller / Marsaglia-like sphere direction
                    let z = 2.0 * lcg(&mut s) - 1.0;
                    let phi = 2.0 * std::f64::consts::PI * lcg(&mut s);
                    let r = (1.0 - z * z).max(0.0).sqrt();
                    pts.push([radii[0] * r * phi.cos(), radii[1] * r * phi.sin(), radii[2] * z]);
                }
            }
            ("sphere_surface", pts)
        }
        // 105..150: cylinders / prisms / coplanar-ring meshes + duplicates + interior (10..3000 points)
        105..=149 => {
            let n = if idx == 105 { 5000 } else { lcg_usize(&mut s, 12, 2000) };
            let rings = lcg_usize(&mut s, 2, 12);
            let sides = lcg_usize(&mut s, 4, 32);
            let mut pts = Vec::with_capacity(n);
            for i in 0..n {
                match i % 5 {
                    0 if !pts.is_empty() => pts.push(pts[i / 2]),
                    1 => {
                        // Interior / random scatter
                        pts.push([2.0 * lcg(&mut s) - 1.0, 2.0 * lcg(&mut s) - 1.0, 2.0 * lcg(&mut s) - 1.0]);
                    }
                    _ => {
                        let ring = lcg_usize(&mut s, 0, rings - 1);
                        let side = lcg_usize(&mut s, 0, sides - 1);
                        let z = -1.0 + 2.0 * (ring as f64) / ((rings - 1).max(1) as f64);
                        let ang = 2.0 * std::f64::consts::PI * (side as f64) / (sides as f64);
                        let rad = 1.0 + 0.2 * ((ring % 2) as f64); // barrel / stepped cylinder
                        pts.push([rad * ang.cos(), rad * ang.sin(), z]);
                    }
                }
            }
            ("cylinder_rings_duplicates", pts)
        }
        // 150..200: general 3D random clouds in skewed boxes + mixtures (10..5000 points)
        _ => {
            let n = match idx {
                150 => 10,
                151 => 5000,
                152 => 4000,
                _ => lcg_usize(&mut s, 10, 2000),
            };
            let a = [1.0 + lcg(&mut s), 0.3 * (lcg(&mut s) - 0.5), 0.2 * (lcg(&mut s) - 0.5)];
            let b = [0.1 * (lcg(&mut s) - 0.5), 0.5 + 2.0 * lcg(&mut s), -0.4 * (lcg(&mut s) - 0.5)];
            let c = [-0.2 * (lcg(&mut s) - 0.5), 0.2 * (lcg(&mut s) - 0.5), 0.8 + 1.5 * lcg(&mut s)];
            let mut pts = Vec::with_capacity(n);
            for i in 0..n {
                if i > 0 && i % 19 == 0 {
                    pts.push(pts[lcg_usize(&mut s, 0, i - 1)]);
                } else {
                    let (u, v, w) = (lcg(&mut s) - 0.5, lcg(&mut s) - 0.5, lcg(&mut s) - 0.5);
                    pts.push([
                        u * a[0] + v * b[0] + w * c[0],
                        u * a[1] + v * b[1] + w * c[1],
                        u * a[2] + v * b[2] + w * c[2],
                    ]);
                }
            }
            ("general_3d_box", pts)
        }
    }
}

fn assert_closed_manifold_convex_and_matches_ref(idx: usize, kind: &str, pts: &[V3]) {
    assert!((10..=5000).contains(&pts.len()), "cloud {idx} ({kind}): size {} out of 10..=5000", pts.len());
    let new_opt = convex_hull(pts);
    let ref_opt = convex_hull_reference(pts);
    assert_eq!(
        new_opt.is_some(),
        ref_opt.is_some(),
        "cloud {idx} ({kind}, n={}): Some/None mismatch vs reference (new={}, ref={})",
        pts.len(),
        new_opt.is_some(),
        ref_opt.is_some()
    );
    let (Some(h), Some(href)) = (new_opt, ref_opt) else {
        return;
    };

    // 1. Closed and 2-manifold (including single-fan vertex links: no pinch vertices)
    let rep = topology_report(&h);
    assert!(
        rep.closed_manifold
            && rep.boundary_edges == 0
            && rep.nonmanifold_edges == 0
            && rep.inconsistent_edges == 0
            && rep.degenerate_faces == 0
            && rep.isolated_vertices == 0
            && rep.components == 1
            && rep.euler == 2,
        "cloud {idx} ({kind}, n={}): not closed genus-0 manifold: {rep:?}",
        pts.len()
    );
    let he = HalfEdgeMesh::from_mesh(&h)
        .unwrap_or_else(|e| panic!("cloud {idx} ({kind}, n={}): HalfEdgeMesh failed: {e}", pts.len()));
    assert!(he.he_twin.iter().all(|&t| t != INVALID), "cloud {idx} ({kind}): boundary half-edge");
    let mut incident_counts = vec![0usize; h.n_verts()];
    for t in &h.triangles {
        for &v in t {
            incident_counts[v as usize] += 1;
        }
    }
    for (v, &cnt) in incident_counts.iter().enumerate() {
        let fan = he.outgoing(v as u32).len();
        assert_eq!(fan, cnt, "cloud {idx} ({kind}): pinch / non-manifold vertex {v} (fan {fan} != {cnt})");
    }

    // 2. Same positive volume as convex_hull_reference within 1e-9 relative
    let vn = signed_volume(&h);
    let vr = signed_volume(&href);
    assert!(vn > 0.0, "cloud {idx} ({kind}): non-positive volume {vn}");
    let rel_err = (vn - vr).abs() / vr.abs();
    assert!(
        rel_err <= 1e-9,
        "cloud {idx} ({kind}, n={}): volume {vn:.15e} vs ref {vr:.15e} (rel_err {rel_err:.3e} > 1e-9)",
        pts.len()
    );

    // 3. Convex: every input point on or inside every face plane within eps
    let diag = cloud_diag(pts);
    let eps = 1e-9 * diag;
    // Allow 1.001 * eps for IEEE-754 dot/cross rounding on the face's own vertices (~1e-15 * diag << 1e-3 * eps)
    let plane_tol = eps * 1.001;
    for (fi, t) in h.triangles.iter().enumerate() {
        let (a, b, c) = (h.positions[t[0] as usize], h.positions[t[1] as usize], h.positions[t[2] as usize]);
        let n = cross(sub(b, a), sub(c, a));
        let nl = norm(n);
        assert!(nl > 0.0, "cloud {idx} ({kind}): zero-area face {fi}");
        for (pi, &p) in pts.iter().enumerate() {
            let sd = dot(n, sub(p, a)) / nl;
            assert!(
                sd <= plane_tol,
                "cloud {idx} ({kind}, n={}): point {pi} outside face {fi} by {sd:.3e} > eps {eps:.3e} (ratio {:.3})",
                pts.len(),
                sd / eps
            );
        }
    }
}

#[test]
fn rt4v_hull_200_seeded_clouds_match_reference_and_are_convex_closed_manifold() {
    let mut non_none = 0usize;
    let mut saw_5000 = false;
    let mut saw_10 = false;
    for idx in 0..200 {
        let (kind, pts) = build_seeded_cloud(idx);
        if pts.len() == 5000 {
            saw_5000 = true;
        }
        if pts.len() == 10 {
            saw_10 = true;
        }
        if convex_hull(&pts).is_some() {
            non_none += 1;
        }
        assert_closed_manifold_convex_and_matches_ref(idx, kind, &pts);
    }
    assert_eq!(non_none, 165, "expected 35 degenerate None clouds and 165 3D hulls");
    assert!(saw_10 && saw_5000, "must exercise both ends of 10..=5000");
}

#[test]
fn rt4v_hull_f32_coplanar_tilted_slabs_stay_closed_manifold() {
    // glTF/GLB components (e.g. modular-metal-gutter) store f32 positions on tilted coplanar plates, where f32
    // rounding (~1e-7 * diag) exceeds eps (1e-9 * diag) and can pinch or puncture the raw visible region.
    let (c1, s1) = (0.41f64.cos(), 0.41f64.sin());
    let (c2, s2) = (0.73f64.cos(), 0.73f64.sin());
    let rot_f32 = |x: f64, y: f64, z: f64| -> V3 {
        let (x1, y1) = (c1 * x - s1 * y, s1 * x + c1 * y);
        let (y2, z2) = (c2 * y1 - s2 * z, s2 * y1 + c2 * z);
        [((x1 + 1.37) as f32) as f64, ((y2 - 0.83) as f32) as f64, ((z2 + 0.29) as f32) as f64]
    };

    for (mode, seeds, n_pts) in [(0u8, &[154u64][..], 60usize), (1u8, &[62u64, 151u64][..], 80usize)] {
        for &seed in seeds {
            let mut st = seed;
            let mut pts = Vec::with_capacity(n_pts);
            for _ in 0..n_pts {
                let (u, v, side) = (lcg(&mut st), lcg(&mut st), lcg(&mut st));
                let k = ((side * 6.0) as usize) % 6;
                let (x, y, z) = if mode == 0 {
                    match k {
                        0 => (0.0, u, v),
                        1 => (1.0, u, v),
                        2 => (u, 0.0, v),
                        3 => (u, 0.2, v),
                        4 => (u, 0.2 * v, 0.0),
                        _ => (u, 0.2 * v, 2.0),
                    }
                } else {
                    match k {
                        0 => (0.0, 0.2 * u, 2.0 * v),
                        1 => (1.0, 0.2 * u, 2.0 * v),
                        2 => (u, 0.0, 2.0 * v),
                        3 => (u, 0.2, 2.0 * v),
                        4 => (u, 0.2 * v, 0.0),
                        _ => (u, 0.2 * v, 2.0),
                    }
                };
                pts.push(rot_f32(x, y, z));
            }
            let h = convex_hull(&pts).unwrap_or_else(|| panic!("mode {mode} seed {seed}: expected 3D hull"));
            let rep = topology_report(&h);
            assert!(
                rep.closed_manifold
                    && rep.boundary_edges == 0
                    && rep.nonmanifold_edges == 0
                    && rep.inconsistent_edges == 0
                    && rep.degenerate_faces == 0
                    && rep.components == 1
                    && rep.euler == 2,
                "mode {mode} seed {seed}: not closed genus-0 manifold: {rep:?}"
            );
            let he = HalfEdgeMesh::from_mesh(&h).expect("manifold half-edge");
            let mut inc = vec![0usize; h.n_verts()];
            for t in &h.triangles {
                for &v in t {
                    inc[v as usize] += 1;
                }
            }
            for (v, &cnt) in inc.iter().enumerate() {
                assert_eq!(he.outgoing(v as u32).len(), cnt, "mode {mode} seed {seed}: pinch vertex {v}");
            }
            let vol = signed_volume(&h);
            assert!(vol > 0.35, "mode {mode} seed {seed}: unexpected volume {vol}");
            if mode == 1 {
                // Exact rotated 1.0 x 0.2 x 2.0 box has volume <= 0.40; check f32-precision convexity too
                assert!(vol <= 0.4001, "mode {mode} seed {seed}: volume {vol} exceeds 1.0*0.2*2.0 box");
                let diag = cloud_diag(&pts);
                for t in &h.triangles {
                    let (a, b, c) = (h.positions[t[0] as usize], h.positions[t[1] as usize], h.positions[t[2] as usize]);
                    let n = cross(sub(b, a), sub(c, a));
                    let nl = norm(n);
                    assert!(nl > 0.0);
                    for p in &pts {
                        let sd = dot(n, sub(*p, a)) / nl;
                        assert!(sd <= 1e-5 * diag, "mode {mode} seed {seed}: point outside by {sd:.3e}");
                    }
                }
            }
        }
    }
}
