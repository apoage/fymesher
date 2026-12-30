//! FYM-Q6: the triangle-pairing walk (`quad::cleanup::pair_by_walk*`, run on every quad LOD and in the extraction) must
//! not check the whole mesh for every candidate path. Before FYM-Q6 each candidate built the full result and ran two
//! full topology checks (O(faces) per candidate; the walk grew like n^2 with the budget). Counts operations, not seconds.
//! One test per binary: the counters are process-wide.
use fymesher_core::quad::cleanup::{pair_by_walk, WALK_CANDIDATES, WALK_CHECK_FACES};
use fymesher_core::quad::poly::{defects, PolyMesh};
use std::sync::atomic::Ordering;

#[test]
fn q6_walk_candidates_cost_their_path_not_the_mesh() {
    // a 100 x 100 quad grid (gently curved) with 24 quads split into two triangles each, spread over the grid
    let n = 100usize;
    let id = |i: usize, j: usize| (i * (n + 1) + j) as u32;
    let mut positions = Vec::new();
    for i in 0..=n {
        for j in 0..=n {
            let (x, y) = (i as f64 / n as f64, j as f64 / n as f64);
            positions.push([x, y, 0.1 * (3.0 * x).sin() * (2.0 * y).cos()]);
        }
    }
    let mut faces: Vec<Vec<u32>> = Vec::new();
    let mut splits = 0;
    for i in 0..n {
        for j in 0..n {
            let q = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
            if i % 20 == 7 && j % 17 == 5 {
                faces.push(vec![q[0], q[1], q[2]]);
                faces.push(vec![q[0], q[2], q[3]]);
                splits += 1;
            } else {
                faces.push(q.to_vec());
            }
        }
    }
    let mut pm = PolyMesh { positions, faces };
    let nf = pm.faces.len() as u64;
    let d0 = defects(&pm);
    let (pairs, _) = pair_by_walk(&mut pm, 8);
    let (c, w) = (WALK_CANDIDATES.load(Ordering::Relaxed), WALK_CHECK_FACES.load(Ordering::Relaxed));
    eprintln!("faces {nf}, splits {splits}: pairs {pairs}, candidates {c}, faces visited {w}");
    assert_eq!(pairs, splits, "every split quad pairs back");
    assert_eq!(pm.n_tris(), 0);
    assert!(defects(&pm) <= d0);
    assert!(c >= pairs as u64);
    // stated bound: a candidate's check visits at most 200 faces (its path, the fans of its vertices, the diagonals
    // around it); the pre-FYM-Q6 walk visited 2 x 10,000 per candidate
    assert!(w <= 200 * c, "walk check work {w} > 200 x {c} candidates ({} per candidate, mesh {nf} faces)", w / c.max(1));
}
