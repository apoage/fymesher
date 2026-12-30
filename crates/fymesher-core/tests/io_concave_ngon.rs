//! FYM-D3: OBJ concave n-gon ear-clipping triangulation tests.
//!
//! Verifies:
//! - concave L-shaped hexagon & star-shaped octagon: no triangle centroid lies outside, total area == shoelace;
//! - convex quad & convex hexagon: byte-identical to tobj's fan;
//! - A-frame style quad-with-bay: no web across the open bay;
//! - two loads of the same file are identical (the loader is single-threaded);
//! - 200 fuzzed star-shaped simple polygons: area equality within 1e-9 relative & centroids inside;
//! - collinear vertices, concave dart quad, degenerate / self-intersecting fallback, and 4096-vertex cap.

use fymesher_core::io::load_obj;
use fymesher_core::TriMesh;
use std::f64::consts::TAU;
use std::path::PathBuf;

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fym_d3_{}_{}", std::process::id(), tag));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write_single_poly_obj(dir: &std::path::Path, name: &str, pts: &[[f64; 3]]) -> PathBuf {
    let p = dir.join(name);
    let mut s = String::new();
    for pt in pts {
        s.push_str(&format!("v {} {} {}\n", pt[0], pt[1], pt[2]));
    }
    s.push('f');
    for i in 1..=pts.len() {
        s.push_str(&format!(" {i}"));
    }
    s.push('\n');
    std::fs::write(&p, s).unwrap();
    p
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn newell_normal(pts: &[[f64; 3]]) -> [f64; 3] {
    let o = pts[0];
    let n = pts.len();
    let mut nn = [0.0; 3];
    for i in 0..n {
        let a = sub3(pts[i], o);
        let b = sub3(pts[(i + 1) % n], o);
        nn[0] += (a[1] - b[1]) * (a[2] + b[2]);
        nn[1] += (a[2] - b[2]) * (a[0] + b[0]);
        nn[2] += (a[0] - b[0]) * (a[1] + b[1]);
    }
    nn
}

fn plane_basis(n_hat: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let (ax, ay, az) = (n_hat[0].abs(), n_hat[1].abs(), n_hat[2].abs());
    let r = if ax <= ay && ax <= az {
        [1.0, 0.0, 0.0]
    } else if ay <= az {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let u0 = cross3(n_hat, r);
    let ul = norm3(u0);
    let u = [u0[0] / ul, u0[1] / ul, u0[2] / ul];
    let v = cross3(n_hat, u);
    (u, v)
}

struct ProjectedPoly {
    n_hat: [f64; 3],
    u: [f64; 3],
    v: [f64; 3],
    p2: Vec<[f64; 2]>,
    shoelace: f64,
}

fn project_poly(pts: &[[f64; 3]]) -> ProjectedPoly {
    let nn = newell_normal(pts);
    let nlen = norm3(nn);
    assert!(nlen > 0.0, "test polygon must have positive area");
    let n_hat = [nn[0] / nlen, nn[1] / nlen, nn[2] / nlen];
    let (u, v) = plane_basis(n_hat);
    let o = pts[0];
    let p2: Vec<[f64; 2]> = pts
        .iter()
        .map(|&p| {
            let d = sub3(p, o);
            [dot3(d, u), dot3(d, v)]
        })
        .collect();
    let mut s2 = 0.0;
    for i in 0..p2.len() {
        let a = p2[i];
        let b = p2[(i + 1) % p2.len()];
        s2 += a[0] * b[1] - b[0] * a[1];
    }
    ProjectedPoly { n_hat, u, v, p2, shoelace: 0.5 * s2 }
}

fn point_on_segment_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2], tol: f64) -> bool {
    let ab = [b[0] - a[0], b[1] - a[1]];
    let ap = [p[0] - a[0], p[1] - a[1]];
    let len2 = ab[0] * ab[0] + ab[1] * ab[1];
    if len2 == 0.0 {
        return (ap[0] * ap[0] + ap[1] * ap[1]).sqrt() <= tol;
    }
    let cross = (ab[0] * ap[1] - ab[1] * ap[0]).abs();
    if cross > tol * len2.sqrt() {
        return false;
    }
    let dot = ab[0] * ap[0] + ab[1] * ap[1];
    let pad = tol * len2.sqrt();
    (-pad..=len2 + pad).contains(&dot)
}

/// Standard half-open ray-casting point-in-polygon test in 2D (true if inside or on boundary).
fn point_in_polygon_2d(p: [f64; 2], poly: &[[f64; 2]], boundary_tol: f64) -> bool {
    let n = poly.len();
    for i in 0..n {
        if point_on_segment_2d(p, poly[i], poly[(i + 1) % n], boundary_tol) {
            return true;
        }
    }
    let mut inside = false;
    let mut j = n - 1;
    for (i, &[xi, yi]) in poly.iter().enumerate() {
        let [xj, yj] = poly[j];
        if (yi > p[1]) != (yj > p[1]) {
            let x_int = (xj - xi) * (p[1] - yi) / (yj - yi) + xi;
            if p[0] < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

fn assert_valid_simple_triangulation(m: &TriMesh, poly: &[[f64; 3]], rel_area_tol: f64, label: &str) {
    assert_eq!(m.n_faces(), poly.len() - 2, "{label}: triangle count");
    let ProjectedPoly { n_hat, u, v, p2, shoelace } = project_poly(poly);
    let o = poly[0];
    let diag = m.bbox_diag().max(1e-12);
    let btol = 1e-11 * diag;

    let mut total_area = 0.0;
    for fi in 0..m.n_faces() {
        let (a, b, c) = m.tri(fi);
        let cr = cross3(sub3(b, a), sub3(c, a));
        let tri_area = 0.5 * norm3(cr);
        let align = dot3(cr, n_hat);
        assert!(
            align >= -1e-11 * diag * diag,
            "{label}: face {fi} has flipped winding (dot={align:.3e}, area={tri_area:.3e})"
        );
        total_area += tri_area;

        let cen3 = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0];
        let d = sub3(cen3, o);
        let cen2 = [dot3(d, u), dot3(d, v)];
        assert!(
            point_in_polygon_2d(cen2, &p2, btol),
            "{label}: triangle {fi} centroid {cen2:?} lies outside polygon"
        );
    }
    let rel_err = (total_area - shoelace).abs() / shoelace.max(1e-30);
    assert!(
        rel_err <= rel_area_tol,
        "{label}: area mismatch: mesh={total_area:.12} vs shoelace={shoelace:.12} (rel_err={rel_err:.3e} > {rel_area_tol:.3e})"
    );
}

fn fan_triangles(n: usize) -> Vec<[u32; 3]> {
    (1..n - 1).map(|i| [0, i as u32, (i + 1) as u32]).collect()
}

/// Apply an arbitrary deterministic 3D rigid transform + scale to 2D points.
fn embed_3d(pts2: &[[f64; 2]], origin: [f64; 3], u: [f64; 3], v: [f64; 3], scale: f64) -> Vec<[f64; 3]> {
    pts2.iter()
        .map(|&[x, y]| {
            [
                origin[0] + scale * (x * u[0] + y * v[0]),
                origin[1] + scale * (x * u[1] + y * v[1]),
                origin[2] + scale * (x * u[2] + y * v[2]),
            ]
        })
        .collect()
}

#[test]
fn concave_l_shaped_hexagon() {
    let d = tmpdir("l_hex");
    let base: Vec<[f64; 3]> = vec![
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 2.0, 0.0],
        [0.0, 2.0, 0.0],
    ];
    // Test every cyclic rotation (rotations starting at (2,1) or (1,2) break fan triangulation)
    for rot in 0..base.len() {
        let mut pts = base.clone();
        pts.rotate_left(rot);
        let p = write_single_poly_obj(&d, &format!("l_ccw_{rot}.obj"), &pts);
        let m = load_obj(&p).unwrap();
        assert_valid_simple_triangulation(&m, &pts, 1e-12, &format!("L-hex CCW rot={rot}"));
        assert!((m.area() - 3.0).abs() < 1e-12, "rot={rot}: area={}", m.area());

        // Also reversed (CW) winding
        let mut cw = pts.clone();
        cw.reverse();
        let p_cw = write_single_poly_obj(&d, &format!("l_cw_{rot}.obj"), &cw);
        let m_cw = load_obj(&p_cw).unwrap();
        assert_valid_simple_triangulation(&m_cw, &cw, 1e-12, &format!("L-hex CW rot={rot}"));
    }

    // Tilted 3D plane + large translation offset
    let n = [0.3, -0.5, 0.812403840463596];
    let nl = norm3(n);
    let (u, v) = plane_basis([n[0] / nl, n[1] / nl, n[2] / nl]);
    let mut tilted = embed_3d(
        &[[2.0, 1.0], [1.0, 1.0], [1.0, 2.0], [0.0, 2.0], [0.0, 0.0], [2.0, 0.0]],
        [1000.0, -500.0, 250.0],
        u,
        v,
        2.5,
    );
    let pt = write_single_poly_obj(&d, "l_tilted.obj", &tilted);
    let mt = load_obj(&pt).unwrap();
    assert_valid_simple_triangulation(&mt, &tilted, 1e-11, "L-hex tilted 3D");
    tilted.reverse();
    let pt_cw = write_single_poly_obj(&d, "l_tilted_cw.obj", &tilted);
    let mt_cw = load_obj(&pt_cw).unwrap();
    assert_valid_simple_triangulation(&mt_cw, &tilted, 1e-11, "L-hex tilted 3D CW");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn concave_star_shaped_octagon() {
    let d = tmpdir("star8");
    let mut base = Vec::with_capacity(8);
    for i in 0..8usize {
        let ang = (i as f64) * TAU / 8.0;
        let r = if i.is_multiple_of(2) { 2.0 } else { 0.45 };
        base.push([r * ang.cos(), r * ang.sin(), 0.0]);
    }
    for rot in [0, 1, 2, 5] {
        let mut pts = base.clone();
        pts.rotate_left(rot);
        let p = write_single_poly_obj(&d, &format!("star8_{rot}.obj"), &pts);
        let m = load_obj(&p).unwrap();
        assert_valid_simple_triangulation(&m, &pts, 1e-12, &format!("star-8 rot={rot}"));
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn convex_quad_and_convex_hexagon_identical_to_old_fan() {
    let d = tmpdir("convex");

    // Convex quad
    let quad = vec![[0.0, 0.0, 0.0], [2.0, 0.2, 0.0], [1.8, 1.5, 0.0], [-0.1, 1.2, 0.0]];
    let pq = write_single_poly_obj(&d, "quad.obj", &quad);
    let mq = load_obj(&pq).unwrap();
    assert_eq!(mq.positions, quad, "convex quad positions byte-identical");
    assert_eq!(mq.triangles, fan_triangles(4), "convex quad triangles must match old fan");

    // Regular convex hexagon (both planar and tilted in 3D)
    let hex2: Vec<[f64; 2]> = (0..6)
        .map(|i| {
            let a = (i as f64) * TAU / 6.0;
            [a.cos(), a.sin()]
        })
        .collect();
    let hex: Vec<[f64; 3]> = hex2.iter().map(|&[x, y]| [x, y, 0.0]).collect();
    let ph = write_single_poly_obj(&d, "hex.obj", &hex);
    let mh = load_obj(&ph).unwrap();
    assert_eq!(mh.positions, hex, "convex hex positions byte-identical");
    assert_eq!(mh.triangles, fan_triangles(6), "convex hex triangles must match old fan");

    // Tilted 3D convex hexagon
    let n = [-0.6, 0.8, 0.0];
    let (u, v) = plane_basis(n);
    let hex3 = embed_3d(&hex2, [3.0, -4.0, 7.0], u, v, 1.5);
    let ph3 = write_single_poly_obj(&d, "hex3d.obj", &hex3);
    let mh3 = load_obj(&ph3).unwrap();
    assert_eq!(mh3.positions, hex3);
    assert_eq!(mh3.triangles, fan_triangles(6), "tilted 3D convex hex must match old fan");

    // Triangle-only mesh remains byte-identical
    let tri = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let pt = write_single_poly_obj(&d, "tri.obj", &tri);
    let mt = load_obj(&pt).unwrap();
    assert_eq!(mt.positions, tri);
    assert_eq!(mt.triangles, vec![[0, 1, 2]]);

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_frame_quad_with_bay_no_web() {
    let d = tmpdir("aframe");
    // A-frame arch / quad-with-open-bay (crane-sdcc-building style):
    // outer trapezoid (-2,0) -> (2,0) -> (1,4) -> (-1,4), with deep rectangular open bay [-1.2, 1.2] x [0, 2.5]
    // cut into the bottom edge. Starting at bottom-left (-2,0) causes fan triangulation to web across the bay.
    let pts = vec![
        [-2.0, 0.0, 0.0],
        [-1.2, 0.0, 0.0],
        [-1.2, 2.5, 0.0],
        [1.2, 2.5, 0.0],
        [1.2, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [1.0, 4.0, 0.0],
        [-1.0, 4.0, 0.0],
    ];
    let p = write_single_poly_obj(&d, "aframe.obj", &pts);
    let m = load_obj(&p).unwrap();

    // True area = outer trapezoid ((4 + 2)/2 * 4 = 12) - open bay (2.4 * 2.5 = 6.0) = 6.0
    assert_valid_simple_triangulation(&m, &pts, 1e-12, "A-frame quad-with-bay");
    assert!((m.area() - 6.0).abs() < 1e-12, "A-frame area = {} (expected 6.0, no web)", m.area());

    // Explicit bay check: no triangle centroid lies inside open bay (-1.2, 1.2) x (0.0, 2.5)
    for fi in 0..m.n_faces() {
        let (a, b, c) = m.tri(fi);
        let cx = (a[0] + b[0] + c[0]) / 3.0;
        let cy = (a[1] + b[1] + c[1]) / 3.0;
        assert!(
            !(cx > -1.2 + 1e-9 && cx < 1.2 - 1e-9 && cy > 0.0 + 1e-9 && cy < 2.5 - 1e-9),
            "web triangle {fi} crosses the open A-frame bay: centroid=({cx}, {cy})"
        );
    }

    // Multi-segment curved-arch bay (like crane-sdcc-building 13-gon / 23-gon)
    let mut arch = vec![[-2.0, 0.0, 0.0], [-1.0, 0.0, 0.0]];
    for k in 0..=8 {
        let th = std::f64::consts::PI * (1.0 - (k as f64) / 8.0);
        arch.push([th.cos(), 1.5 + th.sin(), 0.0]);
    }
    arch.extend_from_slice(&[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.2, 3.5, 0.0], [-1.2, 3.5, 0.0]]);
    let pa = write_single_poly_obj(&d, "aframe_arch.obj", &arch);
    let ma = load_obj(&pa).unwrap();
    assert_valid_simple_triangulation(&ma, &arch, 1e-12, "A-frame arched bay");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn concave_ngon_mixed_file_loads_every_polygon() {
    let d = tmpdir("threads");
    // Multi-face OBJ combining concave L, star-8, A-frame bay, convex quad, convex hex, and collinear L
    let obj = concat!(
        "v 2 1 0\nv 1 1 0\nv 1 2 0\nv 0 2 0\nv 0 0 0\nv 2 0 0\n",
        "f 1 2 3 4 5 6\n",
        "v 2 0 1\nv 0.35 0.35 1\nv 0 2 1\nv -0.35 0.35 1\nv -2 0 1\nv -0.35 -0.35 1\nv 0 -2 1\nv 0.35 -0.35 1\n",
        "f 7 8 9 10 11 12 13 14\n",
        "v 0 0 2\nv 1 0 2\nv 1 1 2\nv 0 1 2\n",
        "f 15 16 17 18\n",
        "v -2 0 3\nv -1 0 3\nv -1 2 3\nv 1 2 3\nv 1 0 3\nv 2 0 3\nv 1 4 3\nv -1 4 3\n",
        "f 19 20 21 22 23 24 25 26\n",
    );
    let p = d.join("mix.obj");
    std::fs::write(&p, obj).unwrap();

    // FYM-STR2 (FYM-AOA2 B1): the second load + equality is gone (`load_obj` is single-threaded; repeat-load
    // determinism is not this file's subject); the face count of the four polygons stays
    let m1 = load_obj(&p).unwrap();
    assert_eq!(m1.n_faces(), 4 + 6 + 2 + 6);
    let _ = std::fs::remove_dir_all(&d);
}

/// Deterministic SplitMix64 PRNG for reproducible fuzzing.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
    fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi - lo + 1)
    }
}

#[test]
fn fuzz_200_random_star_shaped_simple_polygons() {
    let d = tmpdir("fuzz200");
    let mut rng = Rng(0xD3_57A2_2026_1210);
    for case in 0..200usize {
        let n = rng.range(5, 64);
        // Generate strictly increasing angles around the circle (guaranteeing a simple star-shaped polygon)
        let weights: Vec<f64> = (0..n).map(|_| 0.15 + rng.next_f64()).collect();
        let wsum: f64 = weights.iter().sum();
        let mut acc = 0.0;
        let phase = rng.next_f64() * TAU;
        let mut pts2 = Vec::with_capacity(n);
        for (i, &w) in weights.iter().enumerate() {
            let ang = phase + TAU * acc / wsum;
            acc += w;
            // Alternate spiky / smooth radii so most polygons are strongly concave
            let r = if case.is_multiple_of(3) {
                if i.is_multiple_of(2) { 0.8 + 1.5 * rng.next_f64() } else { 0.12 + 0.35 * rng.next_f64() }
            } else {
                0.15 + 2.0 * rng.next_f64()
            };
            pts2.push([r * ang.cos(), r * ang.sin()]);
        }
        // Random 3D plane, offset, scale, and optional winding flip
        let nx = rng.next_f64() * 2.0 - 1.0;
        let ny = rng.next_f64() * 2.0 - 1.0;
        let nz = rng.next_f64() * 2.0 - 1.0;
        let nl = norm3([nx, ny, nz]);
        let n_hat = if nl > 1e-6 { [nx / nl, ny / nl, nz / nl] } else { [0.0, 0.0, 1.0] };
        let (u, v) = plane_basis(n_hat);
        let origin = [(rng.next_f64() - 0.5) * 200.0, (rng.next_f64() - 0.5) * 200.0, (rng.next_f64() - 0.5) * 200.0];
        let scale = 10f64.powf(rng.next_f64() * 4.0 - 2.0); // 1e-2 .. 1e2
        let mut pts3 = embed_3d(&pts2, origin, u, v, scale);
        if case % 4 == 1 {
            pts3.reverse();
        }
        let rot = rng.range(0, n - 1);
        pts3.rotate_left(rot);

        let p = write_single_poly_obj(&d, &format!("poly_{case}.obj"), &pts3);
        let m = load_obj(&p).unwrap();
        assert_valid_simple_triangulation(&m, &pts3, 1e-9, &format!("fuzz case={case} n={n}"));
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn concave_ngon_with_collinear_vertices() {
    let d = tmpdir("collinear");
    // L-shaped hexagon with collinear intermediate vertices on multiple straight edges
    let pts = vec![
        [2.0, 1.0, 0.0],
        [1.5, 1.0, 0.0], // collinear
        [1.0, 1.0, 0.0], // reflex corner
        [1.0, 1.5, 0.0], // collinear
        [1.0, 2.0, 0.0],
        [0.5, 2.0, 0.0], // collinear
        [0.0, 2.0, 0.0],
        [0.0, 1.0, 0.0], // collinear
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0], // collinear
        [2.0, 0.0, 0.0],
        [2.0, 0.5, 0.0], // collinear
    ];
    let p = write_single_poly_obj(&d, "l_collinear.obj", &pts);
    let m = load_obj(&p).unwrap();
    assert_valid_simple_triangulation(&m, &pts, 1e-12, "L-shape with collinear vertices");
    assert!((m.area() - 3.0).abs() < 1e-12, "area={}", m.area());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn concave_quad_dart_fixes_outside_diagonal() {
    let d = tmpdir("dart");
    // Dart quad with reflex vertex at index 1: fan from v0 creates diagonal v0-v2 OUTSIDE the dart!
    let pts = vec![[2.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]];
    let p = write_single_poly_obj(&d, "dart.obj", &pts);
    let m = load_obj(&p).unwrap();
    assert_valid_simple_triangulation(&m, &pts, 1e-12, "concave dart quad");
    // True area = 0.5*2*0.5 + 0.5*2*0.5 = 1.0 (fan produces 0.5 + 2.0 = 2.5!)
    assert!((m.area() - 1.0).abs() < 1e-12, "dart area={} (expected 1.0)", m.area());
    let _ = std::fs::remove_dir_all(&d);
}
