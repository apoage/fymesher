//! FYM-Q6: the ring collapse of the quad LOD chain (`quad::lod::reduce`) must not visit the whole mesh for every ring it
//! TRIES. Before FYM-Q6 each attempt rebuilt the full result and ran the full topology check on it, so a refused ring
//! cost O(faces) and the LOD stage grew like (rings tried) x (faces): a 16,000-triangle LOD took minutes. The bound
//! here counts operations (faces visited), not seconds.
use fymesher_core::bvh::Bvh;
use fymesher_core::quad::lod;
use fymesher_core::quad::poly::{defects, PolyMesh};

/// A closed quad torus (nu x nv) with every vertex moved by a seeded amount, and the smooth torus as reference.
fn noisy_torus(nu: usize, nv: usize, amp: f64) -> (PolyMesh, PolyMesh) {
    use std::f64::consts::PI;
    let (mut smooth, mut noisy) = (Vec::new(), Vec::new());
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    for i in 0..nu {
        let a = 2.0 * PI * i as f64 / nu as f64;
        for j in 0..nv {
            let b = 2.0 * PI * j as f64 / nv as f64;
            let p = [(1.0 + 0.35 * b.cos()) * a.cos(), (1.0 + 0.35 * b.cos()) * a.sin(), 0.35 * b.sin()];
            smooth.push(p);
            let mut q = p;
            for c in &mut q {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                *c += amp * ((x >> 11) as f64 / 9007199254740992.0 - 0.5);
            }
            noisy.push(q);
        }
    }
    let id = |i: usize, j: usize| ((i % nu) * nv + (j % nv)) as u32;
    let faces: Vec<Vec<u32>> = (0..nu).flat_map(|i| (0..nv).map(move |j| vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)])).collect();
    (PolyMesh { positions: noisy, faces: faces.clone() }, PolyMesh { positions: smooth, faces })
}

#[test]
fn q6_ring_attempts_cost_their_neighbourhood_not_the_mesh() {
    // a fine noisy torus (64 x 128 quads): a ring has 64 or 128 quads, the mesh 8,192 faces
    let k = 64;
    let (pm, smooth) = noisy_torus(2 * k, k, 0.6 / k as f64);
    let rt = smooth.triangulate();
    let bvh = Bvh::from_mesh(&rt);
    let budget = pm.tri_count() * 85 / 100;
    let (out, st) = lod::reduce(&pm, budget, &bvh, &rt);
    let w = &st.work;
    eprintln!("faces {}: {:?}; rings collapsed {} refused {} (fold {}, topology {})", pm.faces.len(), w, st.rings_collapsed, st.rings_refused, st.refused_fold, st.refused_topology);
    assert!(out.tri_count() <= budget && out.tri_count() * 10 >= budget * 9, "budget band missed: {}", out.tri_count());
    assert_eq!(defects(&out), 0);
    assert!(!st.tri_fallback && st.rings_collapsed > 0);
    assert_eq!(w.attempts as usize, st.rings_collapsed + st.rings_refused - st.refused_lock);
    // stated bound: one attempt visits at most 40 faces per quad of the tried ring (its quads, their neighbours, the
    // fans of its vertices, the triangulation diagonals around it), never the whole mesh. The pre-FYM-Q6 loop visited
    // all 8,192 faces per attempt: 64 to 128 per ring quad here, and k per ring quad on a k x 2k torus.
    assert!(w.attempt_faces <= 40 * w.attempt_ring_quads, "attempt work {} > 40 x {} tried ring quads", w.attempt_faces, w.attempt_ring_quads);
    // and at most one whole-mesh pass per step (+ the taken ring's result)
    assert!(w.step_faces <= 2 * w.steps * pm.faces.len() as u64);
}
