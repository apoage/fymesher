//! FYM-Q5: `quad --budgets 250,1000,4000` (ascending) on a 4.5k-face prop returned ~248 triangles for all three LODs:
//! the chain extracted at the FIRST budget and only ever reduces. The budgets may come in any order: every LOD must
//! land on its own budget, and the result must be the descending run's result in the given order.
use fymesher_core::math::*;
use fymesher_core::primitives::icosphere;
use fymesher_core::quad::{self, poly::PolyMesh, QuadParams};
use fymesher_core::TriMesh;

/// Same class as the report's bottle: ~5k faces, creases + corners (icosphere pushed onto a cube, seeded bump).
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

fn params() -> QuadParams {
    QuadParams { refit: quad::refit::RefitParams { samples: 20_000, ..Default::default() }, ..Default::default() }
}

#[test]
fn q5_ascending_budgets_each_lod_meets_its_own_budget() {
    let budgets = [300usize, 1200];
    let (lods, rep) = quad::quad_remesh(&input(), &budgets, &params(), &quad::RouteA).unwrap();
    assert_eq!(lods.len(), 2);
    for (k, (l, &b)) in lods.iter().zip(&budgets).enumerate() {
        let t = l.tri_count();
        assert!(t <= b && t as f64 >= 0.9 * b as f64, "LOD {k}: {t} triangles for budget {b} (all LODs: {:?})", lods.iter().map(|l| l.tri_count()).collect::<Vec<_>>());
        assert_eq!(rep.lods[k].budget, b, "LOD {k}: report budget");
        assert_eq!(rep.lods[k].tris, t, "LOD {k}: report tris");
        assert_eq!(rep.lods[k].lod, k, "LOD {k}: report index is the given position");
    }
}

#[test]
fn q5_any_budget_order_gives_the_descending_run_in_the_given_order() {
    let desc = [1200usize, 600, 300];
    let (ld, rd) = quad::quad_remesh(&input(), &desc, &params(), &quad::RouteA).unwrap();
    // given order -> position in `desc`
    for given in [[300usize, 600, 1200], [600, 1200, 300]] {
        let (lg, rg) = quad::quad_remesh(&input(), &given, &params(), &quad::RouteA).unwrap();
        for (k, &b) in given.iter().enumerate() {
            let j = desc.iter().position(|&x| x == b).unwrap();
            assert_eq!(bits(&lg[k]), bits(&ld[j]), "{given:?}: LOD {k} (budget {b}) differs from the descending run's LOD {j}");
            assert_eq!(rg.lods[k].tris, rd.lods[j].tris);
            assert_eq!(rg.lods[k].budget, b);
        }
        assert_eq!(rg.extraction.scale.to_bits(), rd.extraction.scale.to_bits(), "{given:?}: extraction scale");
        assert_eq!(rg.work_faces, rd.work_faces, "{given:?}: working copy size (taken from the largest budget)");
    }
}
