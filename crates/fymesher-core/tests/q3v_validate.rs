//! FYM-Q3v validation & regression tests:
//! 1. `suppress_parallel_snaps` determinism on symmetric equal-length parallel feature rims (`hub` root cause).
//! 2. `close_holes_fallback` closure of >64-edge fan holes, figure-8 pinched holes (`gearbox@2500`), and collinear
//!    3-edge T-junction slits (`gopro_clamp@10000`), plus early-return invariants.
//! 3. `pole_ops` (`reduce_poles`) pole-multiplication refusal (`(7,4,4,4) -> (6,3,5,5)`) and 200-seed property test
//!    (valence energy non-increasing, irregular vertex count non-increasing, 0 flipped faces, manifold preserved).
//! 4. `lod::reduce` incremental fold-count exactness against full fold count (off-by-one mutant target).

use std::collections::HashSet;
use std::f64::consts::{PI, TAU};

use fymesher_core::bvh::Bvh;
use fymesher_core::features::FeatureSet;
use fymesher_core::math::{add, dot, mid, normalize, scale, sub, V3};
use fymesher_core::mesh::{ekey, TriMesh};
use fymesher_core::quad::extract::quad_quality;
use fymesher_core::quad::flow_extract::{close_holes_fallback, HoleFallback, FALLBACK_DP_MAX_EDGES};
use fymesher_core::quad::lod;
use fymesher_core::quad::poles::reduce_poles;
use fymesher_core::quad::poly::{defects, is_valid, PolyMesh};
use fymesher_core::quad::posfield::Snap;
use fymesher_core::quad::suppress_parallel_snaps;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0xD1B5_4A32_D192_ED03))
    }
    fn u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * ((self.u64() >> 11) as f64 / 9007199254740992.0)
    }
    fn usize(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.u64() as usize) % (hi - lo + 1)
    }
}

#[test]
fn q3v_suppress_parallel_snaps_is_deterministic_on_equal_length_symmetric_rims() {
    // Two parallel circular 64-gon rims at z = 0.0 and z = 0.04 with identical non-uniform chord lengths (copied from
    // z = 0.0 to z = 0.04 under distinct vertex ids 0..64 vs 64..128), connected as a closed cylindrical flange.
    let n = 64usize;
    let mut pos = Vec::with_capacity(2 * n);
    let mut angles = Vec::with_capacity(n);
    for k in 0..n {
        let jitter = 0.17 * ((k * 7) % 11) as f64 / 11.0;
        angles.push(TAU * (k as f64 + jitter) / n as f64);
    }
    for z in [0.0, 0.04] {
        for &a in &angles {
            pos.push([a.cos(), a.sin(), z]);
        }
    }
    let mut tris = Vec::with_capacity(2 * n);
    for k in 0..n {
        let kn = (k + 1) % n;
        let (a0, b0) = (k as u32, kn as u32);
        let (a1, b1) = ((n + k) as u32, (n + kn) as u32);
        tris.push([a0, b0, b1]);
        tris.push([a0, b1, a1]);
    }
    let mesh = TriMesh::new(pos, tris);

    let mut base_snap = Vec::with_capacity(2 * n);
    for ring in 0..2 {
        for k in 0..n {
            let prev = ring * n + (k + n - 1) % n;
            let next = ring * n + (k + 1) % n;
            let t = normalize(sub(mesh.positions[next], mesh.positions[prev]));
            base_snap.push(Snap::Line(t));
        }
    }

    let mut ref_snaps: Option<Vec<Snap>> = None;
    for trial in 0..32u64 {
        // Fresh HashSet per trial (distinct RandomState SipHash keys + varied insertion order).
        let mut fs = FeatureSet::default();
        let mut rng = Rng::new(trial + 1);
        let mut raw_edges: Vec<(u32, u32)> = Vec::with_capacity(2 * n);
        for ring in 0..2 {
            for k in 0..n {
                let a = (ring * n + k) as u32;
                let b = (ring * n + (k + 1) % n) as u32;
                raw_edges.push(ekey(a, b));
            }
        }
        // Fisher-Yates shuffle insertion order into the fresh HashSet.
        for i in (1..raw_edges.len()).rev() {
            let j = rng.usize(0, i);
            raw_edges.swap(i, j);
        }
        for e in raw_edges {
            fs.edges.insert(e);
        }
        fs.classify(mesh.n_verts());

        let mut snap = base_snap.clone();
        let dropped = suppress_parallel_snaps(&mesh, &fs, &mut snap, 0.1);
        assert_eq!(dropped, n, "trial {trial}: expected exactly one of the two {n}-vertex rims dropped");
        if let Some(ref want) = ref_snaps {
            assert_eq!(
                &snap, want,
                "trial {trial}: suppress_parallel_snaps flipped which equal-length symmetric rim was dropped!"
            );
        } else {
            ref_snaps = Some(snap);
        }
    }
}

fn quad_torus(nu: usize, nv: usize) -> PolyMesh {
    let mut positions = Vec::with_capacity(nu * nv);
    for i in 0..nu {
        let a = TAU * i as f64 / nu as f64;
        for j in 0..nv {
            let b = TAU * j as f64 / nv as f64;
            positions.push([(1.0 + 0.35 * b.cos()) * a.cos(), (1.0 + 0.35 * b.cos()) * a.sin(), 0.35 * b.sin()]);
        }
    }
    let id = |i: usize, j: usize| ((i % nu) * nv + (j % nv)) as u32;
    let faces = (0..nu)
        .flat_map(|i| (0..nv).map(move |j| vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]))
        .collect();
    PolyMesh { positions, faces }
}

#[test]
fn q3v_close_holes_fallback_closes_dp_fan_pinch_and_slit() {
    let none: HashSet<(u32, u32)> = HashSet::new();

    // 1. Early return on closed mesh leaves mesh and empty vq/flags untouched.
    let full = quad_torus(48, 24);
    let bvh = Bvh::from_mesh(&full.triangulate());
    let mut untouched = full.clone();
    let (mut vq, mut fl) = (Vec::new(), Vec::new());
    let hf0 = close_holes_fallback(&mut untouched, &mut vq, &mut fl, &none, &bvh);
    assert_eq!(hf0, HoleFallback::default());
    assert!(vq.is_empty() && fl.is_empty(), "early return must not resize vq/flags when 0 open edges");
    assert_eq!(untouched.faces, full.faces);

    // 2. DP fallback hole (24 edges > Stage D's 16 cap, <= FALLBACK_DP_MAX_EDGES = 64).
    {
        let mut pm = full.clone();
        let gone: HashSet<usize> = (0..6).flat_map(|i| (0..6).map(move |j| (4 + i) * 24 + (3 + j))).collect();
        pm.faces = pm.faces.into_iter().enumerate().filter(|(k, _)| !gone.contains(k)).map(|(_, f)| f).collect();
        assert_eq!(pm.check().boundary_edges, 24);
        let (mut vq, mut fl) = (Vec::new(), Vec::new());
        let hf = close_holes_fallback(&mut pm, &mut vq, &mut fl, &none, &bvh);
        assert_eq!(pm.check().boundary_edges, 0, "24-edge DP hole: {hf:?}");
        assert_eq!(defects(&pm), 0);
        assert_eq!(hf.dp, 1);
        assert_eq!(hf.left, 0);
    }

    // 3. Fan fallback hole (72 edges > FALLBACK_DP_MAX_EDGES = 64: DP cannot touch it, centre-vertex fan must close it).
    {
        let mut pm = full.clone();
        let (di, dj) = (20usize, 16usize);
        let edges = 2 * (di + dj);
        assert!(edges > FALLBACK_DP_MAX_EDGES);
        let gone: HashSet<usize> = (0..di).flat_map(|i| (0..dj).map(move |j| (4 + i) * 24 + (2 + j))).collect();
        pm.faces = pm.faces.into_iter().enumerate().filter(|(k, _)| !gone.contains(k)).map(|(_, f)| f).collect();
        assert_eq!(pm.check().boundary_edges, edges);
        let (mut vq, mut fl) = (Vec::new(), Vec::new());
        let hf = close_holes_fallback(&mut pm, &mut vq, &mut fl, &none, &bvh);
        assert_eq!(pm.check().boundary_edges, 0, "72-edge fan hole must close: {hf:?}");
        assert_eq!(defects(&pm), 0);
        assert_eq!(hf.dp, 0, "72-edge hole exceeds DP cap and must not use DP");
        assert_eq!(hf.fan, 1, "72-edge hole must be closed by centre-vertex fan");
        assert_eq!(hf.left, 0);
    }

    // 4. Figure-8 pinched 7-edge hole (reproducing gearbox@2500: a 4-edge quad hole and a 3-edge tri hole sharing
    //    only a single pinch corner vertex, so boundary_edges == 7 and pinch_vertices == 1).
    {
        let small = quad_torus(20, 12);
        let sbvh = Bvh::from_mesh(&small.triangulate());
        let mut pm = small.clone();
        // Face (5, 5) = [v(5,5), v(6,5), v(6,6), v(5,6)] and diagonally opposite face (6, 6) = [v(6,6), v(7,6), v(7,7), v(6,7)]
        // share ONLY vertex v(6,6)! Split face (6, 6) into two triangles so removing one triangle + face (5, 5) makes
        // a 4-edge hole + 3-edge hole pinched at v(6,6)!
        let f_quad = 5 * 12 + 5;
        let f_diag = 6 * 12 + 6;
        let qd = pm.faces[f_diag].clone();
        // Keep triangle [qd[0], qd[1], qd[2]] (contains qd[0] = v(6,6))? Wait: if we keep [qd[1], qd[2], qd[3]] and
        // drop [qd[0], qd[1], qd[3]], then qd[0] = v(6,6) IS on the dropped 3-edge hole [qd[0], qd[1], qd[3]]!
        pm.faces[f_diag] = vec![qd[1], qd[2], qd[3]];
        pm.faces.remove(f_quad);
        let c0 = pm.check();
        assert_eq!(c0.boundary_edges, 7, "expected 4 + 3 = 7 figure-8 boundary edges, got {c0:?}");
        assert_eq!(c0.pinch_vertices, 1, "expected 1 pinch vertex at figure-8 crossing, got {c0:?}");
        let (mut vq, mut fl) = (Vec::new(), Vec::new());
        let hf = close_holes_fallback(&mut pm, &mut vq, &mut fl, &none, &sbvh);
        let c1 = pm.check();
        assert_eq!(c1.boundary_edges, 0, "figure-8 pinched hole must close completely: {hf:?} {c1:?}");
        assert_eq!(c1.pinch_vertices, 0, "figure-8 pinch vertex must be resolved: {c1:?}");
        assert_eq!(defects(&pm), 0, "closed figure-8 must have 0 defects: {c1:?}");
        assert!(is_valid(&pm));
        assert_eq!(hf.left, 0);
    }

    // 5. Collinear 3-edge T-junction slit (reproducing gopro_clamp@10000: a quad [a, b, c, d] has a midpoint vertex m
    //    inserted along edge a -> b as [a, m, b, c] + [a, c, d] while the neighbour across b -> a remains undivided,
    //    leaving a zero-area collinear 3-edge loop [a, b, m]).
    {
        let small = quad_torus(20, 12);
        let sbvh = Bvh::from_mesh(&small.triangulate());
        let mut pm = small.clone();
        let fi = 4 * 12 + 4;
        let q = pm.faces[fi].clone();
        let (a, b, c, d) = (q[0], q[1], q[2], q[3]);
        let m_id = pm.positions.len() as u32;
        let m_pos = mid(pm.positions[a as usize], pm.positions[b as usize]);
        pm.positions.push(m_pos);
        pm.faces[fi] = vec![a, m_id, b, c];
        pm.faces.push(vec![a, c, d]);
        let c0 = pm.check();
        assert_eq!(c0.boundary_edges, 3, "expected 3-edge collinear T-junction slit, got {c0:?}");
        let (mut vq, mut fl) = (Vec::new(), Vec::new());
        let hf = close_holes_fallback(&mut pm, &mut vq, &mut fl, &none, &sbvh);
        let c1 = pm.check();
        assert_eq!(c1.boundary_edges, 0, "collinear 3-edge T-junction slit must close: {hf:?} {c1:?}");
        assert_eq!(defects(&pm), 0, "closed T-junction slit must have 0 defects: {c1:?}");
        assert!(is_valid(&pm));
        assert_eq!(hf.left, 0);
        assert!(hf.closed() >= 1);
    }
}

/// Interior free-vertex stats matching `poles.rs`: `(irregular_count, valence_energy)`.
fn free_valence_stats(pm: &PolyMesh, fixed: &[bool]) -> (usize, usize) {
    let n = pm.positions.len();
    let mut val = vec![0i64; n];
    let mut free = vec![true; n];
    for (&(a, b), fs) in &pm.edge_faces() {
        val[a as usize] += 1;
        val[b as usize] += 1;
        if fs.len() != 2 {
            free[a as usize] = false;
            free[b as usize] = false;
        }
    }
    for (v, f) in free.iter_mut().enumerate() {
        if val[v] == 0 || fixed.get(v).copied().unwrap_or(false) {
            *f = false;
        }
    }
    let irr = (0..n).filter(|&v| free[v] && val[v] != 4).count();
    let energy: usize = (0..n).filter(|&v| free[v]).map(|v| ((val[v] - 4) * (val[v] - 4)) as usize).sum();
    (irr, energy)
}

fn flipped_vs_ref(pm: &PolyMesh, bvh: &Bvh, ref_mesh: &TriMesh) -> usize {
    let tm = pm.triangulate();
    (0..tm.n_faces())
        .filter(|&f| {
            let (a, b, c) = tm.tri(f);
            let cen = scale(add(add(a, b), c), 1.0 / 3.0);
            bvh.closest(cen).map(|h| dot(tm.face_normal(f), ref_mesh.face_normal(h.prim as usize)) <= 0.0).unwrap_or(false)
        })
        .count()
}

/// Build a planar 7-quad wheel where vertex 0 has valence 7, ALL 14 1-ring interior vertices `u_0..u_13` have valence 4,
/// and all outer ring vertices lie on the mesh boundary (`free == false`), so `irregular_count == 1` and `energy == 9`.
fn valence7_single_pole_wheel() -> PolyMesh {
    let mut pos = vec![[0.0, 0.0, 0.0]]; // 0: center
    // 1..=14: u_0..u_13
    for m in 0..14usize {
        let r = if m.is_multiple_of(2) { 1.0 } else { 1.18 };
        let a = TAU * m as f64 / 14.0;
        pos.push([r * a.cos(), r * a.sin(), 0.0]);
    }
    // 15..=35: w_0..w_20 at r = 2.1
    for m in 0..21 {
        let a = TAU * (m as f64 - 0.35) / 21.0;
        pos.push([2.1 * a.cos(), 2.1 * a.sin(), 0.0]);
    }
    // 36..=42: m_0..m_6 at r = 2.45
    for k in 0..7 {
        let a = TAU * (2 * k + 1) as f64 / 14.0;
        pos.push([2.45 * a.cos(), 2.45 * a.sin(), 0.0]);
    }
    let u = |m: usize| (1 + (m % 14)) as u32;
    let w = |m: usize| (15 + (m % 21)) as u32;
    let mc = |k: usize| (36 + (k % 7)) as u32;
    let mut faces = Vec::new();
    for k in 0..7 {
        faces.push(vec![0, u(2 * k), u(2 * k + 1), u(2 * k + 2)]);
        faces.push(vec![u(2 * k), w(3 * k), w(3 * k + 1), u(2 * k + 1)]);
        faces.push(vec![u(2 * k + 1), w(3 * k + 1), mc(k), w(3 * k + 2)]);
        faces.push(vec![u(2 * k + 1), w(3 * k + 2), w(3 * k + 3), u(2 * k + 2)]);
    }
    PolyMesh { positions: pos, faces }
}

fn seeded_quad_mesh(seed: u64) -> (PolyMesh, TriMesh, Vec<bool>) {
    let mut rng = Rng::new(seed + 100);
    let mut pm = match seed % 4 {
        0 => {
            // Deformed 3D quad torus
            let nu = rng.usize(10, 14);
            let nv = rng.usize(8, 10);
            let ph1 = rng.f(0.0, TAU);
            let ph2 = rng.f(0.0, TAU);
            let amp = rng.f(0.02, 0.08);
            let mut m = quad_torus(nu, nv);
            for (idx, p) in m.positions.iter_mut().enumerate() {
                let i = idx / nv;
                let j = idx % nv;
                let a = TAU * i as f64 / nu as f64;
                let b = TAU * j as f64 / nv as f64;
                let dr = amp * (2.0 * a + ph1).sin() * (2.0 * b + ph2).cos();
                p[0] *= 1.0 + dr;
                p[1] *= 1.0 + dr;
                p[2] += 0.5 * dr;
            }
            m
        }
        1 => {
            // Subdivided 3D quad cube projected onto a smooth bumped ellipsoid (8 valence-3 corners)
            let n = rng.usize(4, 6);
            let sx = rng.f(0.85, 1.25);
            let sy = rng.f(0.85, 1.25);
            let sz = rng.f(0.85, 1.25);
            let amp = rng.f(0.02, 0.07);
            let ph = rng.f(0.0, TAU);
            let mut map = std::collections::BTreeMap::<(i32, i32, i32), u32>::new();
            let mut positions = Vec::new();
            let ni = n as i32;
            let mut get_v = |gx: i32, gy: i32, gz: i32| -> u32 {
                *map.entry((gx, gy, gz)).or_insert_with(|| {
                    let x = gx as f64 / ni as f64;
                    let y = gy as f64 / ni as f64;
                    let z = gz as f64 / ni as f64;
                    let d = normalize([x, y, z]);
                    let r = 1.0 + amp * (3.0 * d[0] + ph).sin() * (2.0 * d[1]).cos();
                    let id = positions.len() as u32;
                    positions.push([sx * r * d[0], sy * r * d[1], sz * r * d[2]]);
                    id
                })
            };
            let mut faces = Vec::new();
            let step = 2;
            let coords: Vec<i32> = (0..=ni).map(|k| -ni + k * step).collect();
            // 6 faces of cube [-ni, ni]^3 with outward CCW orientation
            for i in 0..n {
                for j in 0..n {
                    let (u0, u1) = (coords[i], coords[i + 1]);
                    let (v0, v1) = (coords[j], coords[j + 1]);
                    // +Z
                    faces.push(vec![get_v(u0, v0, ni), get_v(u1, v0, ni), get_v(u1, v1, ni), get_v(u0, v1, ni)]);
                    // -Z
                    faces.push(vec![get_v(u0, v1, -ni), get_v(u1, v1, -ni), get_v(u1, v0, -ni), get_v(u0, v0, -ni)]);
                    // +X
                    faces.push(vec![get_v(ni, u0, v0), get_v(ni, u1, v0), get_v(ni, u1, v1), get_v(ni, u0, v1)]);
                    // -X
                    faces.push(vec![get_v(-ni, u0, v1), get_v(-ni, u1, v1), get_v(-ni, u1, v0), get_v(-ni, u0, v0)]);
                    // +Y
                    faces.push(vec![get_v(u0, ni, v1), get_v(u1, ni, v1), get_v(u1, ni, v0), get_v(u0, ni, v0)]);
                    // -Y
                    faces.push(vec![get_v(u0, -ni, v0), get_v(u1, -ni, v0), get_v(u1, -ni, v1), get_v(u0, -ni, v1)]);
                }
            }
            PolyMesh { positions, faces }
        }
        2 => {
            // Open curved 3D dome / wave quad patch
            let nx = rng.usize(7, 10);
            let ny = rng.usize(7, 10);
            let amp = rng.f(0.15, 0.45);
            let ph = rng.f(0.0, TAU);
            let mut positions = Vec::new();
            for j in 0..=ny {
                for i in 0..=nx {
                    let x = i as f64 / nx as f64 * 2.0 - 1.0;
                    let y = j as f64 / ny as f64 * 2.0 - 1.0;
                    let z = amp * ((PI * x + ph).sin() * (PI * y).cos() - 0.3 * (x * x + y * y));
                    positions.push([x, y, z]);
                }
            }
            let id = |i: usize, j: usize| (j * (nx + 1) + i) as u32;
            let faces = (0..ny)
                .flat_map(|j| (0..nx).map(move |i| vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]))
                .collect();
            PolyMesh { positions, faces }
        }
        _ => {
            // Closed capped quad prism (nr = 4 * m radial segments so top/bottom caps are pure quad grids!)
            let m = rng.usize(2, 3);
            let nr = 4 * m;
            let nh = rng.usize(4, 6);
            let h = rng.f(0.7, 1.3);
            // Reuse subdivided cube mapped to cylinder-like barrel!
            let ni = m as i32;
            let hi = nh as i32;
            let mut map = std::collections::BTreeMap::<(i32, i32, i32), u32>::new();
            let mut positions = Vec::new();
            let _ = nr;
            let mut get_v = |gx: i32, gy: i32, gz: i32| -> u32 {
                *map.entry((gx, gy, gz)).or_insert_with(|| {
                    let x = gx as f64 / ni as f64;
                    let y = gy as f64 / ni as f64;
                    let z = gz as f64 / hi as f64;
                    let r_xy = (x * x + y * y).sqrt().max(1e-9);
                    let m_xy = x.abs().max(y.abs());
                    let scale_xy = if m_xy > 0.0 { m_xy / r_xy } else { 1.0 };
                    let bulge = 1.0 + 0.15 * (1.0 - z * z);
                    let id = positions.len() as u32;
                    positions.push([x * scale_xy * bulge, y * scale_xy * bulge, h * z]);
                    id
                })
            };
            let mut faces = Vec::new();
            let c_xy: Vec<i32> = (0..=2 * m).map(|k| -ni + k as i32).collect();
            let c_z: Vec<i32> = (0..=2 * nh).map(|k| -hi + k as i32).collect();
            for i in 0..2 * m {
                for j in 0..2 * m {
                    let (u0, u1) = (c_xy[i], c_xy[i + 1]);
                    let (v0, v1) = (c_xy[j], c_xy[j + 1]);
                    faces.push(vec![get_v(u0, v0, hi), get_v(u1, v0, hi), get_v(u1, v1, hi), get_v(u0, v1, hi)]);
                    faces.push(vec![get_v(u0, v1, -hi), get_v(u1, v1, -hi), get_v(u1, v0, -hi), get_v(u0, v0, -hi)]);
                }
            }
            for i in 0..2 * m {
                for j in 0..2 * nh {
                    let (u0, u1) = (c_xy[i], c_xy[i + 1]);
                    let (z0, z1) = (c_z[j], c_z[j + 1]);
                    faces.push(vec![get_v(ni, u0, z0), get_v(ni, u1, z0), get_v(ni, u1, z1), get_v(ni, u0, z1)]);
                    faces.push(vec![get_v(-ni, u0, z1), get_v(-ni, u1, z1), get_v(-ni, u1, z0), get_v(-ni, u0, z0)]);
                    faces.push(vec![get_v(u0, ni, z1), get_v(u1, ni, z1), get_v(u1, ni, z0), get_v(u0, ni, z0)]);
                    faces.push(vec![get_v(u0, -ni, z0), get_v(u1, -ni, z0), get_v(u1, -ni, z1), get_v(u0, -ni, z1)]);
                }
            }
            PolyMesh { positions, faces }
        }
    };

    let smooth_ref = pm.triangulate();
    let bvh = Bvh::from_mesh(&smooth_ref);

    // Perturb topology with seeded valid edge rotations and inverse diagonal collapses to introduce realistic poles.
    let n_pert = rng.usize(4, 10);
    for step in 0..n_pert {
        if step % 3 == 2 {
            // Try an inverse diagonal collapse at a random interior valence-4 vertex -> creates a (3, 3, 5, 5) diamond!
            let vf = pm.vertex_faces();
            let ef = pm.edge_faces();
            let mut bnd = vec![false; pm.positions.len()];
            for (&(a, b), fs) in &ef {
                if fs.len() != 2 {
                    bnd[a as usize] = true;
                    bnd[b as usize] = true;
                }
            }
            let cands: Vec<u32> = (0..pm.positions.len() as u32)
                .filter(|&v| !bnd[v as usize] && vf[v as usize].len() == 4 && vf[v as usize].iter().all(|&f| pm.faces[f as usize].len() == 4))
                .collect();
            if !cands.is_empty() {
                let c = cands[rng.usize(0, cands.len() - 1)];
                let mut ring: Vec<([u32; 4], usize)> = Vec::new();
                for &fi in &vf[c as usize] {
                    let f = &pm.faces[fi as usize];
                    let k = f.iter().position(|&x| x == c).unwrap();
                    ring.push(([f[k], f[(k + 1) % 4], f[(k + 2) % 4], f[(k + 3) % 4]], fi as usize));
                }
                let mut order = vec![0usize];
                let mut ok = true;
                while order.len() < 4 {
                    let last = ring[*order.last().unwrap()].0;
                    if let Some(nx) = (0..4).find(|&k| !order.contains(&k) && ring[k].0[1] == last[3]) {
                        order.push(nx);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && ring[order[3]].0[3] == ring[order[0]].0[1] {
                    let n: Vec<u32> = (0..4).map(|i| ring[order[i]].0[1]).collect();
                    let m: Vec<u32> = (0..4).map(|i| ring[order[i]].0[2]).collect();
                    let mut next = pm.clone();
                    let pc = next.positions[c as usize];
                    let c2 = next.positions.len() as u32;
                    let towards = |q: V3| {
                        let p = add(pc, scale(sub(q, pc), 0.28));
                        bvh.closest(p).map(|h| h.point).unwrap_or(p)
                    };
                    next.positions.push(towards(next.positions[n[2] as usize]));
                    next.positions[c as usize] = towards(next.positions[n[0] as usize]);
                    next.faces[ring[order[0]].1] = vec![c, n[0], m[0], n[1]];
                    next.faces[ring[order[3]].1] = vec![c, n[3], m[3], n[0]];
                    next.faces[ring[order[1]].1] = vec![c2, n[1], m[1], n[2]];
                    next.faces[ring[order[2]].1] = vec![c2, n[2], m[2], n[3]];
                    next.faces.push(vec![c, n[1], c2, n[3]]);
                    let all_q_ok = next.faces.iter().all(|f| {
                        let p = [next.positions[f[0] as usize], next.positions[f[1] as usize], next.positions[f[2] as usize], next.positions[f[3] as usize]];
                        quad_quality(p, 75.0) > 0.15
                    });
                    if all_q_ok && defects(&next) == 0 && flipped_vs_ref(&next, &bvh, &smooth_ref) == 0 {
                        pm = next;
                    }
                }
            }
        } else {
            // Try a random valid interior edge rotation -> creates a (5, 5, 3, 3) pole cluster!
            let ef = pm.edge_faces();
            let interior_edges: Vec<_> = ef.into_iter().filter(|(_, fs)| fs.len() == 2).collect();
            if !interior_edges.is_empty() {
                let idx = rng.usize(0, interior_edges.len() - 1);
                let (_, fs) = &interior_edges[idx];
                let (f1, i1) = (fs[0].0 as usize, fs[0].1 as usize);
                let f2 = fs[1].0 as usize;
                if pm.faces[f1].len() == 4 && pm.faces[f2].len() == 4 {
                    let a1 = pm.faces[f1].clone();
                    let (u, v, a, b) = (a1[i1], a1[(i1 + 1) % 4], a1[(i1 + 2) % 4], a1[(i1 + 3) % 4]);
                    let b2 = pm.faces[f2].clone();
                    if let Some(j) = (0..4).find(|&j| b2[j] == v && b2[(j + 1) % 4] == u) {
                        let (c, d) = (b2[(j + 2) % 4], b2[(j + 3) % 4]);
                        let hex = [u, c, d, v, a, b];
                        if !(0..6).any(|i| (i + 1..6).any(|k| hex[i] == hex[k])) {
                            let (q1, q2) = if step.is_multiple_of(2) {
                                (vec![c, d, v, a], vec![a, b, u, c])
                            } else {
                                (vec![d, v, a, b], vec![b, u, c, d])
                            };
                            let mut next = pm.clone();
                            next.faces[f1] = q1;
                            next.faces[f2] = q2;
                            let q_ok = [f1, f2].into_iter().all(|fi| {
                                let f = &next.faces[fi];
                                let p = [next.positions[f[0] as usize], next.positions[f[1] as usize], next.positions[f[2] as usize], next.positions[f[3] as usize]];
                                quad_quality(p, 75.0) > 0.15
                            });
                            if q_ok && defects(&next) == 0 && flipped_vs_ref(&next, &bvh, &smooth_ref) == 0 {
                                pm = next;
                            }
                        }
                    }
                }
            }
        }
    }

    let fixed = if seed.is_multiple_of(2) {
        Vec::new()
    } else {
        (0..pm.positions.len()).map(|v| (v as u64 + seed).is_multiple_of(11)).collect()
    };
    (pm, smooth_ref, fixed)
}

#[test]
fn q3v_pole_ops_200_seeded_quad_meshes_nonincreasing_irregular_zero_flipped_manifold() {
    // Part 1: Deterministic high-valence single-pole wheel (val(0) = 7 surrounded by valence-4 interior vertices).
    // Without the d_irr <= 0 guard, rotating a spoke turns (7, 4, 4, 4) -> (6, 3, 5, 5), lowering energy 9 -> 7
    // while multiplying irregular interior vertices from 1 to 4!
    {
        let mut wheel = valence7_single_pole_wheel();
        assert_eq!(defects(&wheel), 0);
        let (irr0, en0) = free_valence_stats(&wheel, &[]);
        assert_eq!((irr0, en0), (1, 9), "fixture must have 1 irregular free vertex (valence 7, energy 9)");
        let st = reduce_poles(&mut wheel, &[], None, 8);
        let (irr1, en1) = free_valence_stats(&wheel, &[]);
        assert!(en1 <= en0 && st.energy_after == en1, "energy increased: {en0} -> {en1} ({st:?})");
        assert!(
            irr1 <= irr0,
            "pole_ops multiplied irregular vertices on valence-7 wheel: {irr0} -> {irr1} ({st:?})"
        );
        assert_eq!(defects(&wheel), 0);
    }

    // Part 2: 200 seeded 3D quad meshes (closed & open, free & partially fixed).
    let mut tot_rot = 0usize;
    let mut tot_col = 0usize;
    for seed in 0..200u64 {
        let (mut pm, smooth_ref, fixed) = seeded_quad_mesh(seed);
        let bvh = Bvh::from_mesh(&smooth_ref);
        let chk0 = pm.check();
        let comp0 = pm.n_components();
        assert_eq!(defects(&pm), 0, "seed {seed}: fixture had defects {chk0:?}");
        assert_eq!(flipped_vs_ref(&pm, &bvh, &smooth_ref), 0, "seed {seed}: fixture had flipped faces");
        let (irr0, en0) = free_valence_stats(&pm, &fixed);

        let st = reduce_poles(&mut pm, &fixed, Some(&bvh), 8);
        let (irr1, en1) = free_valence_stats(&pm, &fixed);
        tot_rot += st.rotations;
        tot_col += st.collapses;

        assert_eq!(st.energy_before, en0, "seed {seed}");
        assert_eq!(st.energy_after, en1, "seed {seed}");
        assert!(en1 <= en0, "seed {seed}: valence energy increased {en0} -> {en1} ({st:?})");
        assert!(irr1 <= irr0, "seed {seed}: irregular vertex count increased {irr0} -> {irr1} ({st:?})");

        pm.compact();
        let chk1 = pm.check();
        assert_eq!(defects(&pm), 0, "seed {seed}: pole_ops added defects: {chk1:?} ({st:?})");
        assert!(is_valid(&pm), "seed {seed}: pole_ops broke manifold validity: {chk1:?}");
        assert_eq!(chk1.boundary_edges, chk0.boundary_edges, "seed {seed}: boundary edges changed");
        assert_eq!(chk1.nonmanifold_edges, 0, "seed {seed}: nonmanifold edges");
        assert_eq!(chk1.pinch_vertices, 0, "seed {seed}: pinch vertices");
        assert_eq!(pm.n_components(), comp0, "seed {seed}: component count changed");
        assert_eq!(
            flipped_vs_ref(&pm, &bvh, &smooth_ref),
            0,
            "seed {seed}: pole_ops flipped faces against reference surface ({st:?})"
        );
        for (fi, f) in pm.faces.iter().enumerate() {
            if f.len() == 4 {
                let p = [pm.positions[f[0] as usize], pm.positions[f[1] as usize], pm.positions[f[2] as usize], pm.positions[f[3] as usize]];
                let qq = quad_quality(p, 179.0);
                assert!(qq > 0.0, "seed {seed}: face {fi} has non-positive quad_quality {qq}");
            }
        }
    }
    assert!(
        tot_rot >= 100 && tot_col >= 50,
        "200-seed property test must exercise both ops heavily (rotations={tot_rot}, collapses={tot_col})"
    );
}

#[test]
fn q3v_incremental_fold_count_matches_full_reduce() {
    // Folded noisy quad torus: exercises both ring-collapse incremental fold counts and diagonal-collapse incremental
    // fold counts (debug_assert_eq! + fold refusal stats).
    let nu = 32usize;
    let nv = 14usize;
    let smooth = quad_torus(nu, nv);
    let mut noisy = smooth.clone();
    let mut rng = Rng::new(77);
    for (idx, q) in noisy.positions.iter_mut().enumerate() {
        let i = idx / nv;
        if idx.is_multiple_of(9) {
            let a = TAU * i as f64 / nu as f64;
            let core = [a.cos(), a.sin(), 0.0];
            *q = add(core, scale(sub(*q, core), -0.75));
        }
        for c in q.iter_mut() {
            *c += rng.f(-0.025, 0.025);
        }
    }
    let rt = smooth.triangulate();
    let bvh = Bvh::from_mesh(&rt);
    assert_eq!(defects(&noisy), 0);
    let (red, st) = lod::reduce(&noisy, noisy.tri_count() / 2, &bvh, &rt);
    assert_eq!(defects(&red), 0);
    assert!(st.rings_collapsed > 0, "expected ring collapses: {st:?}");
    assert!(st.refused_fold > 0, "expected fold-guard refusals: {st:?}");
}
