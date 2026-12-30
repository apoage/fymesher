//! FYM-D3: plain QEM decimation of noise-free, dense, plane-heavy meshes. Every collapse inside a flat region costs
//! (almost) exactly 0 and keeps costing 0, so the queue order among those candidates decides how the work spreads.
//! These tests bound the WORK with counts (no wall clock): queue pops per accepted collapse and the largest vertex fan
//! (live vertex->faces list) the loop builds. A noisy twin of the same mesh is the reference for "normal" work.

use fymesher_core::decimate::{try_decimate_detailed, DecimateDetail, DecimateParams, DecimateStats};
use fymesher_core::TriMesh;
use std::collections::HashMap;

/// Closed cube surface split into `n` x `n` quads (two triangles each) per side, outward winding, rotated off the axes
/// (so the plane quadrics carry the usual f64 rounding, as on a real CAD model), optionally displaced along the
/// side normal by a deterministic hash noise of amplitude `noise`.
fn cube_grid(n: u32, noise: f64) -> TriMesh {
    let mut id: HashMap<(u32, u32, u32), u32> = HashMap::new();
    let mut lat: Vec<[u32; 3]> = Vec::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();
    let mut vid = |p: [u32; 3], lat: &mut Vec<[u32; 3]>| -> u32 {
        *id.entry((p[0], p[1], p[2])).or_insert_with(|| {
            lat.push(p);
            (lat.len() - 1) as u32
        })
    };
    // side = (axis, at max?)
    for axis in 0..3usize {
        for hi in [false, true] {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            for i in 0..n {
                for j in 0..n {
                    let corner = |di: u32, dj: u32| {
                        let mut p = [0u32; 3];
                        p[axis] = if hi { n } else { 0 };
                        p[u] = i + di;
                        p[v] = j + dj;
                        p
                    };
                    let q = [corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)];
                    let q = q.map(|p| vid(p, &mut lat));
                    // (u, v, axis) is right-handed: counter-clockwise in (u, v) faces +axis
                    if hi {
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    } else {
                        tris.push([q[0], q[2], q[1]]);
                        tris.push([q[0], q[3], q[2]]);
                    }
                }
            }
        }
    }
    let (c1, s1, c2, s2) = (0.3f64.cos(), 0.3f64.sin(), 0.7f64.cos(), 0.7f64.sin());
    let pos = lat
        .iter()
        .enumerate()
        .map(|(k, p)| {
            let mut x = p.map(|c| c as f64 / n as f64 - 0.5);
            if noise > 0.0 {
                let h = (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                let r = (h >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
                // push along the outward direction (the corner / edge vertices move diagonally: still closed)
                for c in x.iter_mut() {
                    if c.abs() >= 0.5 - 1e-12 {
                        *c += c.signum() * noise * r;
                    }
                }
            }
            // rotate about z by 0.3 rad, then about x by 0.7 rad
            let y = [c1 * x[0] - s1 * x[1], s1 * x[0] + c1 * x[1], x[2]];
            [y[0], c2 * y[1] - s2 * y[2], s2 * y[1] + c2 * y[2]]
        })
        .collect();
    TriMesh::new(pos, tris)
}

fn run(m: &TriMesh, target: usize) -> (TriMesh, DecimateStats, DecimateDetail) {
    try_decimate_detailed(m, &DecimateParams { target_faces: target, zero_ties_by_length: true, ..Default::default() }).unwrap()
}

fn report(name: &str, d: &TriMesh, st: &DecimateStats, det: &DecimateDetail) -> (f64, usize) {
    let lc = &det.loop_counts;
    let per = lc.pops as f64 / lc.accepted.max(1) as f64;
    eprintln!(
        "{name}: faces {} -> {}, accepted {}, pops {}, stale {}, not_edge {}, refused {}, pushes {}, zero_cost_pops {}, max_valence {}, max_heap {}, pops/accepted {per:.2}",
        st.faces_in,
        d.n_faces(),
        lc.accepted,
        lc.pops,
        lc.stale,
        lc.not_edge,
        st.refused,
        lc.pushes,
        lc.zero_cost_pops,
        lc.max_valence,
        lc.max_heap
    );
    (per, lc.max_valence)
}

/// The noise-free cube needs no more queue work per collapse and no bigger fans than its noisy twin (within a
/// factor), and both reach the budget closed.
#[test]
fn d3_noise_free_cube_does_not_build_giant_fans() {
    let n = 60; // 43 200 faces
    let target = 1000;
    let flat = cube_grid(n, 0.0);
    let noisy = cube_grid(n, 5e-4);
    assert_eq!(flat.n_faces(), 43_200);
    let (df, sf, detf) = run(&flat, target);
    let (dn, sn, detn) = run(&noisy, target);
    let (per_f, val_f) = report("flat", &df, &sf, &detf);
    let (per_n, val_n) = report("noisy", &dn, &sn, &detn);
    assert!(df.n_faces() <= target && dn.n_faces() <= target);
    assert!(fymesher_core::topology_report(&df).closed_manifold);
    // the counts that proved the cause (FYM-D3): before the fix the flat cube built a fan of hundreds of faces
    // around one vertex and popped many entries per accepted collapse
    assert!(val_f <= 2 * val_n.max(12), "max valence flat {val_f} vs noisy {val_n}");
    assert!(per_f <= 2.0 * per_n.max(3.0), "pops per accepted collapse flat {per_f:.2} vs noisy {per_n:.2}");
}

/// An exactly flat open grid (every cost is exactly 0.0: a pure tie): bounded fans and queue work.
#[test]
fn d3_exactly_flat_grid_has_bounded_work() {
    let g = fymesher_core::primitives::grid(150); // 45 000 faces, z = 0
    let (d, st, det) = run(&g, 1000);
    let (per, val) = report("grid", &d, &st, &det);
    assert!(d.n_faces() <= 1000);
    assert!(det.loop_counts.zero_cost_pops > 0);
    assert!(val <= 40, "max valence {val}");
    assert!(per <= 20.0, "pops per accepted collapse {per:.2}");
}
