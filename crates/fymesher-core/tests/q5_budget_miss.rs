//! FYM-Q5: the report names every LOD outside `[(1 - BUDGET_TOL) * budget, budget]` (`budgets_missed`) and says why
//! (`lods[k].budget_miss.reason`); `chain_order` records a reordered chain.
use fymesher_core::quad::{self, chain_order, LodReport, QuadReport, BUDGET_TOL};

fn lod(budget: usize, tris: usize, chain_budget: usize, tris_in: usize) -> LodReport {
    let mut l = LodReport { budget, tris, ..Default::default() };
    l.reduce.budget = chain_budget;
    l.reduce.tris_in = tris_in;
    l
}

#[test]
fn q5_tolerance_is_ten_percent_below_and_nothing_above() {
    assert_eq!(BUDGET_TOL, 0.10);
    assert_eq!(lod(1000, 1000, 1000, 4000).budget_miss_of(), None);
    assert_eq!(lod(1000, 900, 1000, 4000).budget_miss_of(), None);
    assert_eq!(lod(1000, 899, 1000, 4000).budget_miss_of().unwrap().reason, "reduced_below_budget");
    assert_eq!(lod(1000, 1001, 1000, 4000).budget_miss_of().unwrap().reason, "over_budget");
}

#[test]
fn q5_reason_input_below_budget_when_the_chain_input_was_already_small() {
    // the bug's shape: LOD 1000 reduced from a 248-triangle LOD
    let m = lod(1000, 248, 1000, 248).budget_miss_of().unwrap();
    assert_eq!(m.reason, "input_below_budget");
    assert_eq!(m.tris_in, 248);
    assert!((m.ratio - 0.248).abs() < 1e-12);
    // guided half mode: the LOD's budget is the full one, the chain pair is the half's (500 of 499 is inside)
    assert_eq!(lod(1000, 700, 500, 499).budget_miss_of().unwrap().reason, "reduced_below_budget");
    assert_eq!(lod(1000, 700, 500, 400).budget_miss_of().unwrap().reason, "input_below_budget");
}

#[test]
fn q5_report_lists_the_missed_lods() {
    let mut r = QuadReport { lods: vec![lod(4000, 3970, 4000, 4100), lod(1000, 248, 1000, 248), lod(250, 248, 250, 3970)], ..Default::default() };
    r.mark_budget_misses();
    assert_eq!(r.budgets_missed, vec![1]);
    assert!(r.lods[0].budget_miss.is_none() && r.lods[2].budget_miss.is_none());
    let j = serde_json::to_value(&r).unwrap();
    assert_eq!(j["budgets_missed"], serde_json::json!([1]));
    assert_eq!(j["lods"][1]["budget_miss"]["reason"], "input_below_budget");
    assert!(j["lods"][0].get("budget_miss").is_none(), "an inside LOD serializes no budget_miss (default bytes)");
    let mut ok = QuadReport { lods: vec![lod(4000, 3970, 4000, 4100)], ..Default::default() };
    ok.mark_budget_misses();
    let j = serde_json::to_value(&ok).unwrap();
    assert!(j.get("budgets_missed").is_none() && j.get("chain_order").is_none(), "nothing added when every LOD is inside");
}

#[test]
fn q5_chain_order() {
    assert_eq!(chain_order(&[4000, 1000, 250]), None);
    assert_eq!(chain_order(&[4000, 4000, 250]), None);
    assert_eq!(chain_order(&[250]), None);
    assert_eq!(chain_order(&[250, 1000, 4000]), Some(vec![2, 1, 0]));
    assert_eq!(chain_order(&[1000, 4000, 250]), Some(vec![1, 0, 2]));
    assert_eq!(chain_order(&[1000, 4000, 1000]), Some(vec![1, 0, 2]), "ties keep the given order");
}

#[test]
fn q5_report_records_the_chain_order_end_to_end() {
    let m = fymesher_core::primitives::icosphere(1.0, 3);
    let p = quad::QuadParams { refit: quad::refit::RefitParams { samples: 5_000, ..Default::default() }, ..Default::default() };
    let (_, r) = quad::quad_remesh(&m, &[150, 600], &p, &quad::RouteA).unwrap();
    assert_eq!(r.chain_order, vec![1, 0]);
    assert_eq!(r.lods.iter().map(|l| l.lod).collect::<Vec<_>>(), vec![0, 1]);
    assert!(r.lods[1].carried, "the 600 LOD is the 150 LOD's input");
    let (_, r) = quad::quad_remesh(&m, &[600, 150], &p, &quad::RouteA).unwrap();
    assert!(r.chain_order.is_empty());
}
