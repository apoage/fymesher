//! FYM-P2: the quad scale ladder runs its rungs in parallel (`quad::ladder_extract`); the LOD meshes, the per-rung
//! scale search and the chosen scale must be bit-identical to the serial run (a pool of 1 thread takes the serial path).
use fymesher_core::math::*;
use fymesher_core::primitives::icosphere;
use fymesher_core::quad::{self, poly::PolyMesh, IntegerSolver, QuadParams};
use fymesher_core::TriMesh;

fn in_pool<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(f)
}

/// Icosphere pushed onto a cube (creases + corners) with a little seeded bump, so rungs give different meshes.
fn input() -> TriMesh {
    let mut m = icosphere(1.0, 4);
    for (i, p) in m.positions.iter_mut().enumerate() {
        let mx = p.iter().map(|x| x.abs()).fold(0.0, f64::max);
        let bump = 1.0 + 0.01 * ((i as f64) * 0.618).sin();
        for x in p.iter_mut() {
            *x = *x / mx * bump;
        }
    }
    m
}

fn bits(pm: &PolyMesh) -> (Vec<[u64; 3]>, Vec<Vec<u32>>) {
    (pm.positions.iter().map(|p: &V3| [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()]).collect(), pm.faces.clone())
}

type Run = (Vec<(Vec<[u64; 3]>, Vec<Vec<u32>>)>, Vec<(u64, usize)>, u64);

fn run(solver: IntegerSolver) -> Run {
    let p = QuadParams { integer_solver: solver, refit: quad::refit::RefitParams { samples: 20_000, ..Default::default() }, ..Default::default() };
    let (lods, rep) = quad::quad_remesh(&input(), &[800, 300], &p, &quad::RouteA).unwrap();
    (lods.iter().map(bits).collect(), rep.scale_search.iter().map(|(s, t)| (s.to_bits(), *t)).collect(), rep.extraction.scale.to_bits())
}

#[test]
fn p2_parallel_ladder_is_bit_identical_to_serial() {
    for solver in [IntegerSolver::Greedy, IntegerSolver::Flow] {
        let serial = in_pool(1, || run(solver));
        let par = in_pool(4, || run(solver));
        assert_eq!(serial.1.len(), QuadParams::default().scale_ladder.len(), "{solver:?}: every rung recorded");
        assert!(serial.1.windows(2).any(|w| w[0].1 != w[1].1), "{solver:?}: rungs differ (else the test is vacuous)");
        assert_eq!(serial.1, par.1, "{solver:?}: scale search (order + triangle counts) differs");
        assert_eq!(serial.2, par.2, "{solver:?}: chosen scale differs");
        assert_eq!(serial.0, par.0, "{solver:?}: LOD meshes differ");
    }
}
